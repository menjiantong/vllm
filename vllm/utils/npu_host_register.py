# SPDX-License-Identifier: Apache-2.0
# [1102 Engram] NPU 主机内存注册与设备视图构造。
#
# Ascend 的 pinned 主机内存（aclrtMallocHost）并不等于 device-addressable：
# 内核要按设备地址访问主机页，必须先 aclrtHostRegister（实测未注册时
# vector core 直接报 507035）。CUDA 侧对应能力是
# torch.ops._C.get_cuda_view_from_cpu_tensor，NPU 构建里没有这个算子，
# 这里用 CANN runtime 的 aclrtHostRegister + torch_npu 的建张量接口补齐，
# 供 Engram cpu_offload、UVA offloader 等路径复用。
#
# 关键约束：
# 1) aclrtHostRegister 是 4 参数接口（ptr, size, type, &devPtr），参数写错
#    会破坏调用栈；type=ACL_HOST_REGISTER_MAPPED(0) 表示映射到设备地址空间。
# 2) 造出来的 NPU tensor 只是主机内存的别名，不拥有存储；注册区间与 CPU
#    张量（owner）必须一直被本模块强引用，直到进程退出，否则会出现
#    “内核读到已释放页”或退出阶段重复释放。
# 3) 先注销注册再销毁视图，退出顺序由 atexit 统一控制。
from __future__ import annotations

import atexit
import ctypes
import logging
import threading
from typing import Any

import torch

logger = logging.getLogger(__name__)

_ACL_SUCCESS = 0
# aclrtHostRegisterType: ACL_HOST_REGISTER_MAPPED
_ACL_HOST_REGISTER_MAPPED = 0

_acl_lib = None
_lock = threading.RLock()
# 已注册区间：base(主机地址) -> {nbytes, dev_ptr, owner}
_regions: dict[int, dict[str, Any]] = {}
# 同一块主机内存可能被多次取视图（weight / scale / 不同调用点），按
# (主机地址, 形状, 步长, dtype, storage_offset) 缓存，保证只造一次。
_views: dict[tuple, torch.Tensor] = {}


def _acl():
    """惰性加载 libascendcl 并声明接口签名（进程内只做一次）。"""
    global _acl_lib
    if _acl_lib is None:
        lib = ctypes.CDLL("libascendcl.so")
        lib.aclrtHostRegister.argtypes = (
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
        )
        lib.aclrtHostRegister.restype = ctypes.c_int
        lib.aclrtHostUnregister.argtypes = (ctypes.c_void_p,)
        lib.aclrtHostUnregister.restype = ctypes.c_int
        _acl_lib = lib
    return _acl_lib


def _find_region(ptr: int) -> tuple[int, dict[str, Any]] | None:
    """返回覆盖 ptr 的已注册区间（按主机地址查找）。"""
    for base, region in _regions.items():
        if base <= ptr < base + region["nbytes"]:
            return base, region
    return None


def register_host_memory(ptr: int, nbytes: int, owner: Any = None) -> int:
    """注册主机内存并返回设备地址；已被覆盖时直接返回已有映射的偏移地址。"""
    if nbytes <= 0:
        return 0
    with _lock:
        found = _find_region(ptr)
        if found is not None:
            base, region = found
            if ptr + nbytes <= base + region["nbytes"]:
                return region["dev_ptr"] + (ptr - base)
        dev_ptr = ctypes.c_void_p()
        rc = _acl().aclrtHostRegister(
            ctypes.c_void_p(ptr),
            ctypes.c_uint64(nbytes),
            _ACL_HOST_REGISTER_MAPPED,
            ctypes.byref(dev_ptr),
        )
        if rc != _ACL_SUCCESS:
            raise RuntimeError(
                f"aclrtHostRegister failed: rc={rc}, ptr=0x{ptr:x}, nbytes={nbytes}"
            )
        _regions[ptr] = {"nbytes": nbytes, "dev_ptr": dev_ptr.value, "owner": owner}
        return dev_ptr.value


def unregister_host_memory(ptr: int) -> None:
    """注销以 ptr 为起始地址的注册区间（Engram 共享表退出时调用）。"""
    with _lock:
        region = _regions.pop(ptr, None)
        if region is None:
            return
        rc = _acl().aclrtHostUnregister(ctypes.c_void_p(ptr))
        if rc != _ACL_SUCCESS:
            logger.warning("aclrtHostUnregister failed: rc=%s, ptr=0x%x", rc, ptr)


def get_npu_view_from_cpu_tensor(cpu_tensor: torch.Tensor) -> torch.Tensor:
    """返回与 CPU 张量共享同一块主机内存的 NPU 张量视图。"""
    import torch_npu

    device = torch.device("npu", torch.npu.current_device())
    if cpu_tensor.numel() == 0:
        return torch.empty(cpu_tensor.shape, dtype=cpu_tensor.dtype, device=device)

    storage = cpu_tensor.untyped_storage()
    storage_base = storage.data_ptr()
    storage_nbytes = storage.nbytes()
    ptr = cpu_tensor.data_ptr()
    tensor_nbytes = storage_nbytes - (ptr - storage_base)

    key = (
        ptr,
        tuple(cpu_tensor.shape),
        tuple(cpu_tensor.stride()),
        cpu_tensor.dtype,
        cpu_tensor.storage_offset(),
    )
    with _lock:
        cached = _views.get(key)
        if cached is not None:
            return cached
        # 整个 storage 一起注册：Engram 的 weight/scale 是同一块 mmap 的两段，
        # 分别注册内嵌指针会因未对齐而失败；统一按 storage 基址注册，
        # 再用偏移换算设备地址。
        if _find_region(storage_base) is None:
            register_host_memory(storage_base, storage_nbytes, owner=cpu_tensor)
        base, region = _find_region(ptr)
        device_ptr = region["dev_ptr"] + (ptr - base)
        meta = {
            "nbytes": tensor_nbytes,
            "data_ptr": device_ptr,
            "size": cpu_tensor.shape,
            "stride": cpu_tensor.stride(),
            "dtype": cpu_tensor.dtype,
            "device": device,
            "storage_offset": 0,
        }
        npu_storage = torch_npu._C._construct_storage_from_data_pointer(
            device_ptr, device, tensor_nbytes
        )
        view = torch_npu._C._construct_NPU_Tensor_From_Storage_And_Metadata(
            meta, npu_storage
        )
        _views[key] = view
        return view


def _shutdown() -> None:
    """先销毁视图（别名），再注销主机注册，避免退出阶段的非法释放。"""
    with _lock:
        _views.clear()
        for ptr in list(_regions):
            unregister_host_memory(ptr)


atexit.register(_shutdown)
