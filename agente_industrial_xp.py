# agente_industrial_xp.py (V5.3 - FULL DUPLEX C/ KERNEL HOOK + TELEMETRIA DE SETAS: COMPATIVEL PYTHON 3.4)
# Teste de envio
import socket
import json
import win32gui
import win32api
import win32con
import win32ui
import os
import tempfile
import zlib
import time
import threading
import ctypes
from ctypes import wintypes
from contextlib import contextmanager

# --- CONFIGURACOES DA TELA E GATILHO ---
PONTO_AZUL = (238, 238)
PONTO_VERMELHO = (834, 239)

AREA_BUSCA = 15
CROP_LARGURA = 1165
CROP_ALTURA = 840

IP_IA = '169.254.87.66'
PORTA_IA = 5001
PORTA_COMANDOS_XP = 5000

# Virtual-Key Codes usados no Windows XP.
VK_0 = 0x30
VK_1 = 0x31
VK_LEFT = 0x25
VK_RIGHT = 0x27
VK_DOWN = 0x28

TECLAS_VIRTUAIS = {
    "0": VK_0,
    "1": VK_1,
    "LEFT": VK_LEFT,
    "RIGHT": VK_RIGHT,
    "DOWN": VK_DOWN,
}

user32 = ctypes.WinDLL('user32', use_last_error=True)

# Modo rapido ativado EXCLUSIVAMENTE pelo ODIN via comando TCP.
# O lease impede o XP de ficar em modo rapido apos falha/reinicio do ODIN.
DEFAULT_CAPTURE_PAUSE_SECONDS = 3.0
SHADOW_CAPTURE_PAUSE_SECONDS = 0.18
SHADOW_LEASE_SECONDS = 25.0
_shadow_capture_until = 0.0
_shadow_capture_wakeup = threading.Event()

# O comando SIDE sincronizado espera terminar qualquer captura XP em curso,
# pressiona DOWN, libera a tecla e espera a interface atualizar antes do ACK.
# Isso impede que o receptor confunda envio TCP com execucao da tecla.
_capture_command_lock = threading.RLock()
SIDE_PREVIEW_SETTLE_SECONDS = 0.35
SIDE_SYNC_ACK = b"ACK_SIDE_KEYUP"

# Diagnostico opt-in local, sem alterar protocolo ou gravar novas imagens.
XP_TIMING_ENABLED = os.environ.get("VISIONX_XP_TIMING") == "1"
_last_capture_timing = None
_side_timing_count = 0
# GetTickCount existe no XP; DWORD faz rollover a cada ~49,7 dias.
_get_tick_count = ctypes.WinDLL("kernel32").GetTickCount
_get_tick_count.argtypes = []
_get_tick_count.restype = wintypes.DWORD


def tick_elapsed_ms(start, end):
    return (int(end) - int(start)) & 0xffffffff


def compression_level(value):
    return int(value) if value in ("1", "3", "6") else 6


XP_ZLIB_LEVEL = compression_level(os.environ.get("VISIONX_XP_ZLIB_LEVEL"))
XP_BMP_MODE = os.environ.get("VISIONX_XP_BMP_MODE", "disk")
_bmp_strategy = None


class FastLoopTrial:
    """Experimento limitado a uma pausa apos envio bem-sucedido com lease."""
    SAMPLE_LIMIT = 20
    DEFAULT_MS = 100
    TRIAL_MS = 50

    def __init__(self, value, report_path):
        self.configured_ms = self.TRIAL_MS if value == "50" else self.DEFAULT_MS
        self.report_path = report_path
        self.failure = None
        self.samples = []
        self.dirty = self.configured_ms == self.TRIAL_MS

    def delay_ms(self, captured, fast_lease):
        if (self.configured_ms == self.TRIAL_MS and self.failure is None
                and captured and fast_lease):
            return self.TRIAL_MS
        return self.DEFAULT_MS

    def should_sample(self, delay_ms):
        return delay_ms == self.TRIAL_MS and len(self.samples) < self.SAMPLE_LIMIT

    def record(self, post_send_tick_ms, loop_tick_ms):
        if len(self.samples) < self.SAMPLE_LIMIT:
            self.samples.append({"post_send_wait_tick_ms": post_send_tick_ms,
                                 "loop_wait_tick_ms": loop_tick_ms})
            if len(self.samples) == self.SAMPLE_LIMIT:
                self.dirty = True

    def fail(self, exc):
        if self.configured_ms == self.TRIAL_MS and self.failure is None:
            self.failure = str(exc)
            self.dirty = True

    def flush(self):
        """Somente startup, 20 amostras ou falha; sempre fora do lock."""
        if not self.dirty:
            return
        self.dirty = False
        report = {
            "schema": "visionx.xp_capture_pacing.v1",
            "configured_fast_loop_ms": self.configured_ms,
            "effective_fast_loop_ms": self.delay_ms(True, True),
            "idle_and_error_loop_ms": self.DEFAULT_MS,
            "post_send_fast_ms": 180,
            "post_send_normal_ms": 3000,
            "side_settle_ms": 350,
            "sample_limit": self.SAMPLE_LIMIT,
            "sample_count": len(self.samples),
            "samples": self.samples,
            "failure": self.failure,
            "scope": "GetTickCount; pausas apos envio, nao ciclo fisico ou uso de CPU.",
        }
        try:
            temp = self.report_path + ".tmp"
            with open(temp, "w") as handle:
                json.dump(report, handle, indent=2, sort_keys=True)
            os.replace(temp, self.report_path)
        except (OSError, ValueError) as exc:
            self.fail("Falha ao gravar relatorio: {0}".format(exc))
            # Nao repetir I/O a cada frame se o relatorio nao puder ser salvo.
            self.dirty = False
            print("XP_PACING: teste desativado; {0}".format(self.failure))


_fast_loop_trial = None
_side_phase_trial = None


class SidePhaseTrial:
    """Gate local opt-in apos ACK; nunca substitui o gate do receptor."""
    HOLD_MS = 375
    MAX_SAMPLE_AGE_MS = 10000
    SAMPLE_LIMIT = 20

    def __init__(self, report_path):
        self.report_path = report_path
        self.ack_tick = None
        self.requested_wait_ms = 0
        self.samples = []
        self.failure = None
        self.dirty = True

    def arm(self, tick, fast):
        # Chamado sob o mesmo lock de captura, depois de sendall do ACK.
        self.ack_tick = tick if fast and self.failure is None else None
        self.requested_wait_ms = 0

    def remaining_ms(self, tick, fast):
        if not fast or self.failure is not None:
            self.ack_tick = None
            return 0
        if self.ack_tick is None:
            return 0
        elapsed = tick_elapsed_ms(self.ack_tick, tick)
        if elapsed > self.MAX_SAMPLE_AGE_MS:
            self.ack_tick = None
            return 0
        remaining = max(0, self.HOLD_MS - elapsed)
        self.requested_wait_ms += remaining
        return remaining

    def record_sent(self, start_tick, fast):
        # Somente o primeiro envio bem-sucedido apos o ultimo ACK.
        if self.ack_tick is None:
            return
        elapsed = tick_elapsed_ms(self.ack_tick, start_tick)
        self.ack_tick = None
        if not fast or self.failure is not None or elapsed > self.MAX_SAMPLE_AGE_MS:
            return
        if elapsed < self.HOLD_MS:
            self.fail("Captura iniciada antes do limite local.")
            return
        if len(self.samples) < self.SAMPLE_LIMIT:
            self.samples.append({"ack_to_capture_start_tick_ms": elapsed,
                                 "requested_extra_wait_ms": self.requested_wait_ms})
            if len(self.samples) == self.SAMPLE_LIMIT:
                self.dirty = True

    def fail(self, exc):
        if self.failure is None:
            self.failure = str(exc)
            self.dirty = True
        self.ack_tick = None

    def flush(self):
        if not self.dirty:
            return
        self.dirty = False
        report = {
            "schema": "visionx.xp_side_phase.v1",
            "enabled": self.failure is None,
            "hold_after_ack_ms": self.HOLD_MS,
            "fast_loop_ms": 100,
            "post_send_fast_ms": 180,
            "side_settle_ms": 350,
            "sample_count": len(self.samples),
            "sample_limit": self.SAMPLE_LIMIT,
            "samples": self.samples,
            "failure": self.failure,
            "scope": "GetTickCount local XP; primeiro envio apos ACK em ate 10 s; "
                     "nao mede recepcao ODIN nem iluminacao fisica.",
        }
        try:
            temp = self.report_path + ".tmp"
            with open(temp, "w") as handle:
                json.dump(report, handle, indent=2, sort_keys=True)
            os.replace(temp, self.report_path)
        except (OSError, ValueError) as exc:
            self.fail("Falha no relatorio: {0}".format(exc))
            self.dirty = False
            print("XP_SIDE_PHASE: desativado; {0}".format(self.failure))


def configurar_fase_side():
    global _side_phase_trial
    if os.environ.get("VISIONX_XP_SIDE_PHASE") != "1":
        return
    if _fast_loop_trial.configured_ms != FastLoopTrial.DEFAULT_MS:
        print(">>> XP SIDE PHASE desativado: requer FAST_LOOP_MS=100")
        return
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "xp_side_phase.json")
    _side_phase_trial = SidePhaseTrial(path)
    _side_phase_trial.flush()
    print(">>> XP SIDE PHASE: {0}".format(
        "375 ms apos ACK (experimental)" if _side_phase_trial.failure is None else "fallback"))


@contextmanager
def capture_slot():
    """Verificar o ultimo ACK sob lock; qualquer espera fica fora do lock."""
    while True:
        with _capture_command_lock:
            phase = _side_phase_trial
            remaining = (phase.remaining_ms(_get_tick_count(),
                         pausa_pos_envio() == SHADOW_CAPTURE_PAUSE_SECONDS)
                         if phase is not None else 0)
            if remaining == 0:
                yield
                return
        # Um DOWN novo pode chegar enquanto dormimos. Reavaliar sob lock.
        time.sleep(remaining / 1000.0)


def configurar_pausa_captura():
    global _fast_loop_trial
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "xp_capture_pacing.json")
    _fast_loop_trial = FastLoopTrial(os.environ.get("VISIONX_XP_FAST_LOOP_MS"), path)
    if _fast_loop_trial.configured_ms == FastLoopTrial.TRIAL_MS:
        _fast_loop_trial.flush()
    print(">>> Pausa adicional apos envio rapido: {0} ms".format(
        _fast_loop_trial.delay_ms(True, True)))


def configurar_bmp():
    global _bmp_strategy
    if XP_BMP_MODE not in ("audit", "ram"):
        print(">>> BMP DISCO (padrao)")
        return
    try:
        from xp_capture_bmp import BmpCaptureStrategy, GdiBmpReader
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "xp_bmp_audit.json")
        _bmp_strategy = BmpCaptureStrategy(XP_BMP_MODE, CROP_LARGURA, CROP_ALTURA,
                                           _get_tick_count, GdiBmpReader(), path)
        # Limpar relatorio antigo para nao confundir sessoes.
        if os.path.exists(path):
            os.remove(path)
        print(">>> BMP {0}: auditoria inicial; enviando DISCO".format(XP_BMP_MODE.upper()))
    except Exception as exc:
        _bmp_strategy = None
        print(">>> BMP DISCO (fallback: {0})".format(exc))


def timing_ms(start, end):
    return round((end - start) * 1000.0, 3)


def configurar_captura_sombra(habilitado):
    global _shadow_capture_until
    _shadow_capture_until = (
        time.time() + SHADOW_LEASE_SECONDS if habilitado else 0.0
    )
    if habilitado:
        # Acorda a primeira espera de 3s assim que o ODIN ativa Sombra.
        _shadow_capture_wakeup.set()

def pausa_pos_envio():
    if time.time() < _shadow_capture_until:
        return SHADOW_CAPTURE_PAUSE_SECONDS
    return DEFAULT_CAPTURE_PAUSE_SECONDS

def aguardar_proximo_envio():
    pausa = pausa_pos_envio()
    despertou = _shadow_capture_wakeup.wait(pausa)
    if despertou:
        _shadow_capture_wakeup.clear()
        # Nao usar captura instantanea apos mudanca de luz.
        if pausa_pos_envio() < DEFAULT_CAPTURE_PAUSE_SECONDS:
            time.sleep(SHADOW_CAPTURE_PAUSE_SECONDS)


def eh_azul(cor):
    r = cor & 0xFF
    g = (cor >> 8) & 0xFF
    b = (cor >> 16) & 0xFF
    return b > 160 and r < 100 and g < 100


def eh_vermelho(cor):
    r = cor & 0xFF
    g = (cor >> 8) & 0xFF
    b = (cor >> 16) & 0xFF
    return r > 160 and b < 100 and g < 100


def check_trigger():
    desktop_hwnd = win32gui.GetDesktopWindow()
    desktop_dc = win32gui.GetWindowDC(desktop_hwnd)

    achou_azul = False
    achou_vermelho = False

    try:
        for dx in range(-AREA_BUSCA, AREA_BUSCA):
            for dy in range(-AREA_BUSCA, AREA_BUSCA):
                cor = win32gui.GetPixel(
                    desktop_dc,
                    PONTO_AZUL[0] + dx,
                    PONTO_AZUL[1] + dy,
                )
                if eh_azul(cor):
                    achou_azul = True
                    break
            if achou_azul:
                break

        for dx in range(-AREA_BUSCA, AREA_BUSCA):
            for dy in range(-AREA_BUSCA, AREA_BUSCA):
                cor = win32gui.GetPixel(
                    desktop_dc,
                    PONTO_VERMELHO[0] + dx,
                    PONTO_VERMELHO[1] + dy,
                )
                if eh_vermelho(cor):
                    achou_vermelho = True
                    break
            if achou_vermelho:
                break
    finally:
        win32gui.ReleaseDC(desktop_hwnd, desktop_dc)

    return achou_azul and achou_vermelho


def capturar_recorte(timing=None):
    if timing is not None:
        started = time.perf_counter()
    hdesktop = win32gui.GetDesktopWindow()
    desktop_dc = win32gui.GetWindowDC(hdesktop)
    mem_dc = None
    screenshot = None
    raw = None
    try:
        img_dc = win32ui.CreateDCFromHandle(desktop_dc)
        mem_dc = img_dc.CreateCompatibleDC()
        strategy = _bmp_strategy
        original = None
        if strategy is not None and strategy.failure is None:
            original = strategy.reader.original_bitmap(mem_dc.GetSafeHdc())
        screenshot = win32ui.CreateBitmap()
        screenshot.CreateCompatibleBitmap(img_dc, CROP_LARGURA, CROP_ALTURA)
        mem_dc.SelectObject(screenshot)
        mem_dc.BitBlt((0, 0), (CROP_LARGURA, CROP_ALTURA), img_dc,
                      (0, 0), win32con.SRCCOPY)
        if timing is not None:
            bitblt_done = time.perf_counter()
            timing["capture_gdi_ms"] = timing_ms(started, bitblt_done)
        caminho_temp = os.path.join(tempfile.gettempdir(), "aoi_trigger.bmp")

        def disk():
            screenshot.SaveBitmapFile(mem_dc, caminho_temp)
            if timing is not None:
                timing["bmp_write_ms"] = timing_ms(bitblt_done, time.perf_counter())
            with open(caminho_temp, "rb") as handle:
                return handle.read()

        def ram():
            return strategy.reader.capture(desktop_dc, mem_dc.GetSafeHdc(),
                                           screenshot.GetHandle(), original,
                                           CROP_LARGURA, CROP_ALTURA)

        if strategy is None:
            raw, mode = disk(), "disk"
        else:
            raw, mode = strategy.choose(disk, ram)
    finally:
        # Libera GDI inclusive se GetDIBits ou SaveBitmapFile falhar.
        try:
            if mem_dc is not None:
                mem_dc.DeleteDC()
        finally:
            try:
                if screenshot is not None and screenshot.GetHandle():
                    win32gui.DeleteObject(screenshot.GetHandle())
            finally:
                win32gui.ReleaseDC(hdesktop, desktop_dc)

    if timing is not None:
        read_done = time.perf_counter()
        timing["bmp_prepare_and_cleanup_ms"] = timing_ms(bitblt_done, read_done)
        timing["bmp_mode"] = mode
        compress_tick_start = _get_tick_count()
    compressed = zlib.compress(raw, XP_ZLIB_LEVEL)
    if timing is not None:
        timing["compress_ms"] = timing_ms(read_done, time.perf_counter())
        timing["compress_tick_ms"] = tick_elapsed_ms(compress_tick_start, _get_tick_count())
        timing["compression_level"] = XP_ZLIB_LEVEL
        timing["bmp_bytes"] = len(raw)
        timing["compressed_bytes"] = len(compressed)
    return compressed


# =====================================================================
# FUNCOES: TECLADO FANTASMA E COMUNICADOR BIDIRECIONAL
# =====================================================================

def apertar_tecla_fisica(tecla_str):
    tecla = str(tecla_str).strip().upper()
    codigo = TECLAS_VIRTUAIS.get(tecla)

    if codigo is None:
        print(
            "\n[FANTASMA] Comando de tecla desconhecido: '{0}'.".format(
                tecla
            )
        )
        return False

    print(
        "\n[FANTASMA] A IA comandou. Pressionando '{0}' fisicamente...".format(
            tecla
        )
    )

    win32api.keybd_event(codigo, 0, 0, 0)
    time.sleep(0.05)
    win32api.keybd_event(codigo, 0, win32con.KEYEVENTF_KEYUP, 0)
    return True


def selecionar_side_sincronizado(conexao):
    """Mesmo lock, tecla, espera e ACK; medicao opcional fora do caminho de rede."""
    global _side_timing_count
    if not XP_TIMING_ENABLED:
        with _capture_command_lock:
            if apertar_tecla_fisica("DOWN"):
                time.sleep(SIDE_PREVIEW_SETTLE_SECONDS)
                conexao.sendall(SIDE_SYNC_ACK)
                if _side_phase_trial is not None:
                    _side_phase_trial.arm(_get_tick_count(),
                        pausa_pos_envio() == SHADOW_CAPTURE_PAUSE_SECONDS)
        return

    started = time.perf_counter()
    started_tick = _get_tick_count()
    report = None
    with _capture_command_lock:
        acquired = time.perf_counter()
        acquired_tick = _get_tick_count()
        # Snapshot protegido pelo mesmo lock. O ultimo envio pode ter
        # ocorrido antes da solicitacao: nao atribuir sua duracao ao lock.
        previous = _last_capture_timing
        if apertar_tecla_fisica("DOWN"):
            key_done = time.perf_counter()
            key_done_tick = _get_tick_count()
            time.sleep(SIDE_PREVIEW_SETTLE_SECONDS)
            settled = time.perf_counter()
            settled_tick = _get_tick_count()
            conexao.sendall(SIDE_SYNC_ACK)
            ack_sent = time.perf_counter()
            ack_tick = _get_tick_count()
            if _side_phase_trial is not None:
                _side_phase_trial.arm(ack_tick,
                    pausa_pos_envio() == SHADOW_CAPTURE_PAUSE_SECONDS)
            _side_timing_count += 1
            report = {
                "schema": "visionx.xp_side_timing.v2",
                "configured_settle_ms": SIDE_PREVIEW_SETTLE_SECONDS * 1000,
                "tick_ms": {
                    "lock_wait": tick_elapsed_ms(started_tick, acquired_tick),
                    "keydown_keyup": tick_elapsed_ms(acquired_tick, key_done_tick),
                    "settle": tick_elapsed_ms(key_done_tick, settled_tick),
                    "ack_send": tick_elapsed_ms(settled_tick, ack_tick),
                    "command_to_ack": tick_elapsed_ms(started_tick, ack_tick),
                },
                "side_number": _side_timing_count,
                "lock_wait_ms": timing_ms(started, acquired),
                "keydown_keyup_ms": timing_ms(acquired, key_done),
                "settle_ms": timing_ms(key_done, settled),
                "ack_send_ms": timing_ms(settled, ack_sent),
                "command_to_ack_ms": timing_ms(started, ack_sent),
                "last_capture": previous["metrics"] if previous else None,
                "last_capture_end_relative_to_command_ms": (
                    timing_ms(started, previous["ended_at"]) if previous else None
                ),
            }
    # Nunca escrever diagnostico enquanto a captura esta bloqueada.
    # O ACK ja foi enviado; falha de stdout nao deve mudar o comando.
    if report is not None:
        try:
            print("XP_TIMING " + json.dumps(report, sort_keys=True))
        except (IOError, ValueError):
            pass


def servidor_de_comandos():
    servidor = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    servidor.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    servidor.bind(('0.0.0.0', PORTA_COMANDOS_XP))
    servidor.listen(1)

    while True:
        conexao = None
        try:
            conexao, _ = servidor.accept()
            comando = conexao.recv(1024).decode('utf-8').strip()

            if comando == "VISIONX_SHADOW_ON":
                configurar_captura_sombra(True)
                conexao.sendall(b"ACK_SHADOW_ON")
            elif comando == "VISIONX_SHADOW_OFF":
                configurar_captura_sombra(False)
                conexao.sendall(b"ACK_SHADOW_OFF")
            elif comando == "PRESS_0":
                apertar_tecla_fisica("0")
            elif comando == "PRESS_1":
                apertar_tecla_fisica("1")
            elif comando == "PRESS_LEFT":
                apertar_tecla_fisica("LEFT")
            elif comando == "PRESS_DOWN":
                apertar_tecla_fisica("DOWN")
            elif comando == "PRESS_DOWN_SYNC":
                # Nao publicar ACK antes de concluir a captura antiga,
                # injetar a seta e acomodar a interface AOI.
                selecionar_side_sincronizado(conexao)
            elif comando == "PRESS_RIGHT":
                apertar_tecla_fisica("RIGHT")
            else:
                print(
                    "\n[FANTASMA] Comando recebido e ignorado: '{0}'.".format(
                        comando
                    )
                )

        except Exception as e:
            print("-> Erro no servidor de comandos: {0}".format(e))
        finally:
            if conexao is not None:
                try:
                    conexao.close()
                except Exception:
                    pass


def enviar_aviso_teclado_ia(mensagem):
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(2.0)
        s.connect((IP_IA, PORTA_IA))

        pacote = mensagem.ljust(16).encode('utf-8')
        s.send(pacote)
        s.close()
    except Exception as e:
        print("-> Erro ao avisar a IA sobre o teclado: {0}".format(e))


# =====================================================================
# KERNEL HOOK GLOBAL (INTERCEPTADOR DE TECLADO INCONDICIONAL)
# =====================================================================

WH_KEYBOARD_LL = 13
WM_KEYDOWN = 0x0100

CMPFUNC = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_void_p),
)


def hook_proc(nCode, wParam, lParam):
    if nCode >= 0 and wParam == WM_KEYDOWN:
        vkCode = lParam[0]

        # 0x30 = Tecla '0' | 0x31 = Tecla '1'
        # 0x60 = Numpad '0' | 0x61 = Numpad '1'
        if vkCode == 0x30 or vkCode == 0x60:
            print(
                "\n[TECLADO KERNEL] Operador apertou '0' "
                "(Falha Falsa). Avisando IA..."
            )
            threading.Thread(
                target=enviar_aviso_teclado_ia,
                args=("CMD_OK",),
            ).start()

        elif vkCode == 0x31 or vkCode == 0x61:
            print(
                "\n[TECLADO KERNEL] Operador apertou '1' "
                "(Defeito Real). Avisando IA..."
            )
            threading.Thread(
                target=enviar_aviso_teclado_ia,
                args=("CMD_NG",),
            ).start()

        elif vkCode == VK_LEFT:
            print(
                "\n[TECLADO KERNEL] Seta ESQUERDA detectada "
                "(TOP). Avisando IA..."
            )
            threading.Thread(
                target=enviar_aviso_teclado_ia,
                args=("CMD_TOP",),
            ).start()

        elif vkCode == VK_DOWN:
            print(
                "\n[TECLADO KERNEL] Seta BAIXO detectada "
                "(SIDE). Avisando IA..."
            )
            threading.Thread(
                target=enviar_aviso_teclado_ia,
                args=("CMD_SIDE",),
            ).start()

        elif vkCode == VK_RIGHT:
            print(
                "\n[TECLADO KERNEL] Seta DIREITA detectada "
                "(MID). Avisando IA..."
            )
            threading.Thread(
                target=enviar_aviso_teclado_ia,
                args=("CMD_MID",),
            ).start()

    return user32.CallNextHookEx(None, nCode, wParam, lParam)


def iniciar_hook_teclado():
    """Roda o interceptador na camada mais baixa do Windows."""
    pointer = CMPFUNC(hook_proc)
    hook_id = user32.SetWindowsHookExA(
        WH_KEYBOARD_LL,
        pointer,
        win32api.GetModuleHandle(None),
        0,
    )

    if not hook_id:
        print("-> Erro fatal ao instalar o gancho de teclado no Kernel.")
        return

    msg = wintypes.MSG()
    while user32.GetMessageA(ctypes.byref(msg), None, 0, 0) != 0:
        user32.TranslateMessage(ctypes.byref(msg))
        user32.DispatchMessageA(ctypes.byref(msg))

    user32.UnhookWindowsHookEx(hook_id)


# =====================================================================
# LOOP PRINCIPAL DO AGENTE
# =====================================================================

def loop_vigia_tela():
    """Movemos o loop visual para uma Thread separada."""
    global _last_capture_timing
    while True:
        captured = False
        post_send_tick_ms = None
        trial = _fast_loop_trial
        try:
            # Uma captura iniciada antes de DOWN nao pode atravessar
            # o ACK do PRESS_DOWN_SYNC e parecer uma captura SIDE nova.
            with capture_slot():
                timing = {} if XP_TIMING_ENABLED else None
                if timing is not None:
                    capture_started = time.perf_counter()
                if check_trigger():
                    if timing is not None:
                        trigger_done = time.perf_counter()
                        timing["trigger_ms"] = timing_ms(capture_started, trigger_done)
                    phase = _side_phase_trial
                    phase_start = _get_tick_count() if phase is not None else None
                    phase_fast = (pausa_pos_envio() == SHADOW_CAPTURE_PAUSE_SECONDS
                                  if phase is not None else False)
                    print("!!! GATILHO DETECTADO - ENVIANDO FOTO PARA IA !!!")
                    servidor_ia = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    try:
                        servidor_ia.settimeout(5.0)
                        servidor_ia.connect((IP_IA, PORTA_IA))
                        if timing is not None:
                            connected = time.perf_counter()
                            timing["connect_and_setup_ms"] = timing_ms(trigger_done, connected)
                        dados_zip = capturar_recorte(timing)
                        if timing is not None:
                            prepared = time.perf_counter()
                            timing["prepare_image_ms"] = timing_ms(connected, prepared)
                        servidor_ia.send(
                            str(len(dados_zip)).ljust(16).encode('utf-8')
                        )
                        servidor_ia.sendall(dados_zip)
                        if timing is not None:
                            timing["image_send_ms"] = timing_ms(prepared, time.perf_counter())
                    finally:
                        servidor_ia.close()
                    if timing is not None:
                        ended = time.perf_counter()
                        timing["capture_lock_held_ms"] = timing_ms(capture_started, ended)
                        _last_capture_timing = {"metrics": timing, "ended_at": ended}
                    captured = True
                    if phase is not None:
                        phase.record_sent(phase_start, phase_fast)
                else:
                    captured = False
            # Nao segurar o lock durante a pausa de captura (0,18-3 s).
            if captured:
                sample_wait = (trial is not None and trial.should_sample(
                    trial.delay_ms(True, pausa_pos_envio() == SHADOW_CAPTURE_PAUSE_SECONDS)))
                wait_start = _get_tick_count() if sample_wait else None
                aguardar_proximo_envio()
                if wait_start is not None:
                    post_send_tick_ms = tick_elapsed_ms(wait_start, _get_tick_count())
        except Exception as e:
            captured = False
            if trial is not None and pausa_pos_envio() == SHADOW_CAPTURE_PAUSE_SECONDS:
                trial.fail(e)
            if _side_phase_trial is not None:
                with _capture_command_lock:
                    _side_phase_trial.fail(e)
            print(
                "-> Erro: PC moderno nao respondeu "
                "(Porta 5001). {0}".format(e)
            )

        # Fora do lock e depois do envio; nao grava imagem de auditoria.
        if _bmp_strategy is not None:
            _bmp_strategy.flush_report()
        # Nao acelerar polling ocioso, erro ou modo sem lease. A pausa
        # principal de 180 ms (inclusive wakeup ON) permanece intacta.
        delay_ms = (trial.delay_ms(captured, pausa_pos_envio() == SHADOW_CAPTURE_PAUSE_SECONDS)
                    if trial is not None else 100)
        sample = (trial is not None and post_send_tick_ms is not None
                  and trial.should_sample(delay_ms))
        started = _get_tick_count() if sample else None
        time.sleep(delay_ms / 1000.0)
        if sample:
            trial.record(post_send_tick_ms, tick_elapsed_ms(started, _get_tick_count()))
        if trial is not None:
            trial.flush()
        if _side_phase_trial is not None:
            _side_phase_trial.flush()


def iniciar_agente():
    print("==========================================")
    print(">>> AGENTE VISIONX V5.3 - FULL DUPLEX (KERNEL HOOK + TELEMETRIA DE SETAS)")
    print(">>> Monitorando Tela, Rede e Teclado Fisico (Global)...")
    print(">>> ZLIB nivel {0} (sem perdas)".format(XP_ZLIB_LEVEL))
    configurar_bmp()
    configurar_pausa_captura()
    configurar_fase_side()
    if XP_TIMING_ENABLED:
        print(">>> Diagnostico SIDE XP_TIMING ativo (perf_counter + GetTickCount)")
    print(">>> Comandos: 0, 1, LEFT, DOWN, RIGHT | Retorno: OK, NG, TOP, SIDE, MID")
    print("==========================================")

    # 1. Liga o Ouvinte da IA (Porta 5000)
    t_comandos = threading.Thread(target=servidor_de_comandos)
    t_comandos.daemon = True
    t_comandos.start()

    # 2. Liga o Vigia Visual da Tela (Olhando as barras coloridas)
    t_tela = threading.Thread(target=loop_vigia_tela)
    t_tela.daemon = True
    t_tela.start()

    # 3. Trava a Main Thread no Loop de Mensagens do Windows Hook
    # Isso garante que mesmo minimizado ou clicando fora, o XP sentira o teclado.
    iniciar_hook_teclado()


if __name__ == "__main__":
    iniciar_agente()
