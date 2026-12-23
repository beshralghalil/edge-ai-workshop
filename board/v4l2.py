"""Minimal V4L2 capture (multiplanar, mmap) in plain Python: no OpenCV, no v4l2-ctl pipe.

Each frame comes as a view into the driver's buffer (no copy) plus the kernel's timestamp, so the
pipeline can show what a copy costs and how old a frame really is when the decision is made."""
import ctypes as C
import fcntl
import mmap
import os
import select
import time

CAPTURE_MPLANE, MEMORY_MMAP = 9, 1
NV12 = int.from_bytes(b"NV12", "little")


class PlanePixFormat(C.Structure):
    _pack_ = 1
    _fields_ = [("sizeimage", C.c_uint32), ("bytesperline", C.c_uint32), ("reserved", C.c_uint16 * 6)]


class PixFormatMplane(C.Structure):
    _pack_ = 1
    _fields_ = [("width", C.c_uint32), ("height", C.c_uint32), ("pixelformat", C.c_uint32),
                ("field", C.c_uint32), ("colorspace", C.c_uint32), ("plane_fmt", PlanePixFormat * 8),
                ("num_planes", C.c_uint8), ("flags", C.c_uint8), ("enc", C.c_uint8),
                ("quantization", C.c_uint8), ("xfer_func", C.c_uint8), ("reserved", C.c_uint8 * 7)]


class _FmtUnion(C.Union):
    _fields_ = [("pix_mp", PixFormatMplane), ("raw", C.c_uint8 * 200), ("_align", C.c_void_p)]


class Format(C.Structure):
    _fields_ = [("type", C.c_uint32), ("fmt", _FmtUnion)]


class RequestBuffers(C.Structure):
    _fields_ = [("count", C.c_uint32), ("type", C.c_uint32), ("memory", C.c_uint32),
                ("capabilities", C.c_uint32), ("flags", C.c_uint8), ("reserved", C.c_uint8 * 3)]


class Plane(C.Structure):
    _fields_ = [("bytesused", C.c_uint32), ("length", C.c_uint32), ("mem_offset", C.c_uint64),
                ("data_offset", C.c_uint32), ("reserved", C.c_uint32 * 11)]


class Buffer(C.Structure):
    _fields_ = [("index", C.c_uint32), ("type", C.c_uint32), ("bytesused", C.c_uint32),
                ("flags", C.c_uint32), ("field", C.c_uint32), ("tv_sec", C.c_long), ("tv_usec", C.c_long),
                ("timecode", C.c_uint8 * 16), ("sequence", C.c_uint32), ("memory", C.c_uint32),
                ("planes", C.c_void_p), ("length", C.c_uint32), ("reserved2", C.c_uint32),
                ("request_fd", C.c_int32)]


# layouts must match <linux/videodev2.h> on 64-bit Linux, or every ioctl below is garbage
assert (C.sizeof(Format), C.sizeof(RequestBuffers), C.sizeof(Plane), C.sizeof(Buffer)) == (208, 20, 64, 88)


def _iowr(nr, size):
    return (3 << 30) | (size << 16) | (ord("V") << 8) | nr


S_FMT, REQBUFS = _iowr(5, C.sizeof(Format)), _iowr(8, C.sizeof(RequestBuffers))
QUERYBUF, QBUF, DQBUF = (_iowr(n, C.sizeof(Buffer)) for n in (9, 15, 17))
STREAMON, STREAMOFF = (1 << 30) | (4 << 16) | (ord("V") << 8) | 18, (1 << 30) | (4 << 16) | (ord("V") << 8) | 19


class Capture:
    """with Capture("/dev/video31", 2560, 1920) as cam:
           view, t, seq = cam.get()     # view: memoryview of the driver buffer, valid until the next get()"""

    def __init__(self, device, width, height, buffers=4):
        self.fd = os.open(device, os.O_RDWR | os.O_NONBLOCK)
        f = Format(type=CAPTURE_MPLANE)
        f.fmt.pix_mp.width, f.fmt.pix_mp.height, f.fmt.pix_mp.pixelformat = width, height, NV12
        f.fmt.pix_mp.num_planes = 1
        fcntl.ioctl(self.fd, S_FMT, f)
        p = f.fmt.pix_mp
        self.width, self.height, self.stride = p.width, p.height, p.plane_fmt[0].bytesperline
        req = RequestBuffers(count=buffers, type=CAPTURE_MPLANE, memory=MEMORY_MMAP)
        fcntl.ioctl(self.fd, REQBUFS, req)
        self.maps, self.held = [], None
        for i in range(req.count):
            plane, b = self._buf(i)
            fcntl.ioctl(self.fd, QUERYBUF, b)
            self.maps.append(mmap.mmap(self.fd, plane.length, mmap.MAP_SHARED, mmap.PROT_READ,
                                       offset=plane.mem_offset))
            fcntl.ioctl(self.fd, QBUF, b)
        fcntl.ioctl(self.fd, STREAMON, C.c_int(CAPTURE_MPLANE))

    def _buf(self, index=0):
        plane = Plane()
        b = Buffer(index=index, type=CAPTURE_MPLANE, memory=MEMORY_MMAP, length=1)
        b.planes = C.addressof(plane)
        b._plane = plane                                   # keep it alive while the kernel may write to it
        return plane, b

    def get(self, newest=False, timeout=2.0):
        """Next frame: (memoryview of NV12 bytes, kernel timestamp in CLOCK_MONOTONIC s, sequence number).
        The driver hands out the OLDEST filled buffer; newest=True returns the older ones unread.
        The previous frame's buffer goes back to the driver, so its view must not be used any more."""
        self.release()
        if not select.select([self.fd], [], [], timeout)[0]:
            raise TimeoutError("no frame from the camera")
        while True:
            plane, b = self._buf()
            try:
                fcntl.ioctl(self.fd, DQBUF, b)
            except BlockingIOError:                        # no newer frame waiting
                break
            self.release()
            self.held, size = b, plane.bytesused or self.stride * self.height * 3 // 2
            if not newest:
                break
        b = self.held
        return memoryview(self.maps[b.index])[:size], b.tv_sec + b.tv_usec / 1e6, b.sequence

    def release(self):
        """Give the current frame's buffer back to the driver now (after copying it, for example)."""
        if self.held is not None:
            fcntl.ioctl(self.fd, QBUF, self.held)
            self.held = None

    def close(self):
        try:
            fcntl.ioctl(self.fd, STREAMOFF, C.c_int(CAPTURE_MPLANE))
        finally:
            for m in self.maps:
                try:
                    m.close()
                except BufferError:                        # a caller still holds a view; the OS frees it on exit
                    pass
            os.close(self.fd)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def now():
    """The clock the kernel stamps frames with."""
    return time.clock_gettime(time.CLOCK_MONOTONIC)
