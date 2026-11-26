# -*- coding: utf-8 -*-
"""BMP em RAM experimental. Python 3.4, sem rede/teclas, GDI via ctypes."""
import ctypes
import json
import os
import struct
from ctypes import wintypes

HEADER = struct.Struct("<IiiHHIIiiII")
FILE_HEADER = struct.Struct("<2sIHHI")
AUDIT_COUNT = 10
AUDIT_GAP_MS = 5000


def elapsed_ms(start, end):
    return (int(end) - int(start)) & 0xffffffff


def make_bmp(width, height, pixels):
    """BI_RGB 32bpp, linhas bottom-up, BGRX (sem conversao de cor)."""
    size = width * height * 4
    if width <= 0 or height <= 0 or len(pixels) != size:
        raise ValueError("Tamanho de pixels BMP invalido.")
    return (FILE_HEADER.pack(b"BM", 54 + size, 0, 0, 54)
            + HEADER.pack(40, width, height, 1, 32, 0, size, 0, 0, 0, 0)
            + pixels)


def bitmap_payload(raw, width, height):
    """Aceitar apenas o layout 32bpp BI_RGB comprovavel, sem inverter/cortar."""
    if len(raw) < 54:
        raise ValueError("BMP truncado.")
    signature, size, _, _, offset = FILE_HEADER.unpack_from(raw)
    header = HEADER.unpack_from(raw, 14)
    if (signature != b"BM" or size != len(raw) or offset != 54
            or header[:6] != (40, width, height, 1, 32, 0)
            or header[6] not in (0, width * height * 4)
            or len(raw) != offset + width * height * 4):
        raise ValueError("Layout BMP legado nao compativel com RAM 32bpp.")
    return memoryview(raw)[offset:]


class UnsafeBitmapState(RuntimeError):
    """Nao transmitir quando a selecao GDI nao puder ser restaurada."""


class GdiBmpReader:
    def __init__(self):
        gdi = ctypes.WinDLL("gdi32", use_last_error=True)
        self.current = gdi.GetCurrentObject
        self.current.argtypes = [wintypes.HDC, wintypes.UINT]
        self.current.restype = wintypes.HANDLE
        self.select = gdi.SelectObject
        self.select.argtypes = [wintypes.HDC, wintypes.HANDLE]
        self.select.restype = wintypes.HANDLE
        self.read = gdi.GetDIBits
        self.read.argtypes = [wintypes.HDC, wintypes.HANDLE, wintypes.UINT,
                              wintypes.UINT, ctypes.c_void_p, ctypes.c_void_p,
                              wintypes.UINT]
        self.read.restype = ctypes.c_int
        self.invalid_handle = ctypes.c_void_p(-1).value

    def valid_handle(self, handle):
        return handle not in (None, 0, self.invalid_handle)

    def original_bitmap(self, dc):
        return self.current(dc, 7)  # OBJ_BITMAP

    def capture(self, desktop_dc, memory_dc, bitmap, original, width, height):
        if not self.valid_handle(original) or self.current(memory_dc, 7) != bitmap:
            raise ValueError("Bitmap GDI nao selecionado como esperado.")
        # GetDIBits exige HBITMAP fora de qualquer DC.
        displaced = self.select(memory_dc, original)
        if not self.valid_handle(displaced):
            # Se a selecao falhou, o bitmap original da captura deve continuar ativo.
            if self.current(memory_dc, 7) != bitmap:
                raise UnsafeBitmapState("Selecao GDI desconhecida.")
            raise ValueError("Nao foi possivel deselecionar bitmap.")
        try:
            if displaced != bitmap:
                raise ValueError("Selecao GDI inesperada.")
            size = width * height * 4
            info = ctypes.create_string_buffer(
                HEADER.pack(40, width, height, 1, 32, 0, size, 0, 0, 0, 0), 40)
            pixels = ctypes.create_string_buffer(size)
            rows = self.read(desktop_dc, bitmap, 0, height, pixels, info, 0)
            if rows != height or HEADER.unpack(info.raw)[:6] != (40, width, height, 1, 32, 0):
                raise ValueError("GetDIBits retornou formato/linhas inesperados.")
            return make_bmp(width, height, pixels.raw)
        finally:
            restored = self.select(memory_dc, bitmap)
            if not self.valid_handle(restored) or self.current(memory_dc, 7) != bitmap:
                raise UnsafeBitmapState("Nao foi possivel restaurar selecao GDI.")


class BmpCaptureStrategy:
    """Audit transmite SEMPRE legado. RAM exige dez pares da mesma sessao."""
    def __init__(self, mode, width, height, tick, reader, report_path):
        if mode not in ("audit", "ram"):
            raise ValueError("Modo BMP desconhecido.")
        self.mode = mode
        self.width = width
        self.height = height
        self.tick = tick
        self.reader = reader
        self.report_path = report_path
        self.samples = []
        self.last_sample = None
        self.failure = None
        self.dirty = False
        self.ram_frames = 0

    @property
    def verified(self):
        return (self.failure is None and len(self.samples) == AUDIT_COUNT
                and all(row["exact_pixels"] for row in self.samples))

    def fail(self, exc):
        self.failure = str(exc)
        self.dirty = True

    def choose(self, disk, ram):
        """Callbacks leem o MESMO BitBlt. Nunca usa imagem de evento anterior."""
        if self.failure is not None:
            return disk(), "disk_fallback"
        if self.verified:
            if self.mode == "audit":
                return disk(), "disk_audited"
            try:
                raw = ram()
                self.ram_frames += 1
                # Uma segunda escrita confirma pelo menos um frame RAM.
                if self.ram_frames == 1:
                    self.dirty = True
                return raw, "ram"
            except UnsafeBitmapState as exc:
                self.fail(exc)
                raise
            except Exception as exc:
                self.fail(exc)
                return disk(), "disk_fallback"
        now = self.tick()
        if self.last_sample is not None and elapsed_ms(self.last_sample, now) < AUDIT_GAP_MS:
            return disk(), "disk"
        self.last_sample = now
        start = self.tick()
        legacy = disk()
        disk_done = self.tick()
        try:
            candidate = ram()
            ram_done = self.tick()
            exact = bitmap_payload(legacy, self.width, self.height) == bitmap_payload(
                candidate, self.width, self.height)
            self.samples.append({"exact_pixels": exact,
                                 "disk_tick_ms": elapsed_ms(start, disk_done),
                                 "ram_tick_ms": elapsed_ms(disk_done, ram_done),
                                 "disk_bytes": len(legacy), "ram_bytes": len(candidate)})
            if not exact:
                self.fail("Pixels BGRX divergentes.")
            elif self.verified:
                self.dirty = True
        except UnsafeBitmapState as exc:
            self.fail(exc)
            raise
        except Exception as exc:
            self.fail(exc)
        return legacy, "disk_audit"

    def report(self):
        return {"schema": "visionx.xp_bmp_audit.v1", "mode": self.mode,
                "width": self.width, "height": self.height,
                "verified": self.verified, "required_pairs": AUDIT_COUNT,
                "sample_gap_ms": AUDIT_GAP_MS, "samples": self.samples,
                "failure": self.failure, "ram_frames_at_report": self.ram_frames,
                "scope": "Mesmo BitBlt; igualdade BGRX integral; GetTickCount; nao confirma luz fisica."}

    def flush_report(self):
        """Chamar fora do lock. No maximo fim da auditoria, primeiro RAM, falha."""
        if not self.dirty:
            return
        self.dirty = False
        temp = self.report_path + ".tmp"
        try:
            with open(temp, "w") as handle:
                json.dump(self.report(), handle, indent=2, sort_keys=True)
            os.replace(temp, self.report_path)
        except (OSError, ValueError) as exc:
            print("XP_BMP: falha ao salvar relatorio: {0}".format(exc))
