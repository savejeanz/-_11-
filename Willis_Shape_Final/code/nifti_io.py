"""NIfTI IO and spatial checks used by the final experiment."""
import gzip
import struct

import numpy as np
from scipy.spatial.transform import Rotation

NEIGHBORS = np.ones((3, 3, 3), dtype=bool)
TOLERANCE_MM = 0.001
DTYPES = {2: "u1", 4: "<i2", 8: "<i4", 16: "<f4", 64: "<f8", 256: "i1", 512: "<u2"}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def geometry(header):
    # Same grid includes dimensions, pixdim/qfac, units, and both transform forms.
    return tuple(header[start:stop] for start, stop in
                 ((40, 56), (76, 92), (123, 124), (252, 328)))


def spatial_transforms(header):
    qcode, scode = struct.unpack_from("<2h", header, 252)
    values = np.array(struct.unpack_from("<18f", header, 256))
    transforms = []
    if qcode:
        quaternion = np.append(values[:3], np.sqrt(max(0.0, 1.0 - values[:3] @ values[:3])))
        qfac, dx, dy, dz = struct.unpack_from("<4f", header, 76)
        linear = Rotation.from_quat(quaternion).as_matrix() @ np.diag([dx, dy, -dz if qfac < 0 else dz])
        transforms.append(np.column_stack((linear, values[3:6])))
    if scode:
        transforms.append(values[6:].reshape(3, 4))
    return transforms


def load_overlay(path):
    with gzip.open(path, "rb") as stream:
        data = stream.read()
    if len(data) < 352 or data[:4] != b"\x5c\x01\x00\x00" or data[344:348] != b"n+1\x00":
        raise ValueError(f"{path}: expected little-endian single-file NIfTI-1")
    dims = struct.unpack_from("<8h", data, 40)
    dtype, bits = struct.unpack_from("<2h", data, 70)
    offset, slope, intercept = struct.unpack_from("<3f", data, 108)
    if (dims[0] != 3 or min(dims[1:4]) <= 0 or (dtype, bits) != (2, 8)
            or not np.isfinite(offset) or offset < 352 or offset != int(offset)
            or not (slope == 0 or (slope == 1 and intercept == 0))
            or (data[123] & 7) != 2):
        raise ValueError(f"{path}: expected three-dimensional unscaled uint8 data in mm")
    spacing = np.array(struct.unpack_from("<3f", data, 80))
    if not np.all(np.isfinite(spacing) & (spacing > 0)):
        raise ValueError(f"{path}: invalid spacing")
    if struct.unpack_from("<h", data, 254)[0] > 0:
        affine = np.array(struct.unpack_from("<12f", data, 280)).reshape(3, 4)[:, :3]
        if not np.allclose(affine.T @ affine, np.diag(spacing**2), rtol=1e-4, atol=1e-5):
            raise ValueError(f"{path}: unsupported sheared or inconsistently scaled geometry")
    count = int(np.prod(dims[1:4]))
    if len(data) < int(offset) + count:
        raise ValueError(f"{path}: incomplete NIfTI voxel data")
    raw = np.frombuffer(data, dtype=np.uint8, count=count, offset=int(offset))
    labels = raw.reshape(dims[1:4], order="F")
    if np.any(labels > 3):
        raise ValueError(f"{path}: found labels outside 0–3")
    return labels, spacing, data[:int(offset)]


def save_mask(path, labels, header):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = bytearray(header)
    struct.pack_into("<2f", header, 124, float(labels.max()), 0.0)
    temporary = path.with_name(path.name + ".tmp")
    with gzip.open(temporary, "wb") as stream:
        stream.write(header)
        stream.write(labels.astype(np.uint8).tobytes(order="F"))
    temporary.replace(path)


def read_nifti(path, data=False):
    with gzip.open(path, "rb") as stream:
        header = stream.read(352)
        check(len(header) == 352 and header[:4] == b"\x5c\x01\x00\x00"
              and header[344:348] == b"n+1\x00", f"{path}: invalid NIfTI-1")
        nd, *dims = struct.unpack_from("<8h", header, 40)
        shape = tuple(dims[:3])
        transforms = spatial_transforms(header)
        check(nd == 3 and min(shape) > 0 and transforms and (header[123] & 7) in (0, 2),
              f"{path}: missing or unsupported 3D coordinates")
        affine = np.eye(4)
        affine[:3] = transforms[-1]
        if not data:
            return header, shape, affine
        kind, bits = struct.unpack_from("<2h", header, 70)
        dtype = np.dtype(DTYPES[kind])
        offset = struct.unpack_from("<f", header, 108)[0]
        check(dtype.itemsize * 8 == bits and offset >= 352 and offset == int(offset),
              f"{path}: invalid data layout")
        stream.seek(int(offset))
        voxels = np.frombuffer(stream.read(), dtype=dtype).reshape(shape, order="F")
        return header, shape, affine, voxels


def find_crop(source_shape, source_affine, target_shape, target_affine):
    index_map = np.linalg.solve(source_affine, target_affine)
    # Only integer slicing is accepted. No interpolation is required on matching grids.
    start = np.rint(index_map[:3, 3]).astype(int)
    stop = start + target_shape
    limits = np.asarray(target_shape) - 1
    corners = np.column_stack((np.indices((2, 2, 2)).reshape(3, -1).T * limits, np.ones(8)))
    shift = np.eye(4)
    shift[:3, 3] = start
    error = float(np.linalg.norm((corners @ (source_affine @ shift - target_affine).T)[:, :3], axis=1).max())
    if error > TOLERANCE_MM or (start < 0).any() or (stop > source_shape).any():
        return None
    return tuple(slice(a, b) for a, b in zip(start, stop)), error


def scaled_intensity(header, voxels):
    slope, intercept = struct.unpack_from("<2f", header, 112)
    if slope == 0 or not np.isfinite(slope):
        slope, intercept = 1, 0
    check(np.isfinite(intercept), "Invalid NIfTI intensity intercept")
    intensity = voxels.astype(np.float32) * slope + intercept
    check(np.isfinite(intensity).all(), "Non-finite MRA intensity")
    return intensity
