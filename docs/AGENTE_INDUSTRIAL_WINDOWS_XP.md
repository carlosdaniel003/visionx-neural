# Agente Industrial do Windows XP — referência operacional

## Objetivo deste documento

Este documento registra o papel do arquivo `agente_industrial_xp.py` dentro da arquitetura do **VisionX Neural** e a forma correta de mantê-lo.

> **Regra importante:** o arquivo `agente_industrial_xp.py` mantido no GitHub deve ser tratado como **cópia de referência/consulta**. Alterar a cópia documentada no repositório **não altera automaticamente** o arquivo que está sendo executado na máquina Windows XP da AOI.

Quando uma alteração nesse agente for necessária, o usuário deve ser informado de que precisa **atualizar manualmente o arquivo no Windows XP** antes que a mudança passe a valer na AOI.

## Atualização de escopo em 07/10/2026 — multilight geral no ODIN

O ODIN da branch `central` passou a reutilizar a sequência já existente
`SIDE → TOP → MID → SIDE` para **todas as categorias AOI válidas recebidas pela
rede**, e não apenas para adesivo.

Esta generalização acontece integralmente no computador novo. **Não exige nova
alteração do `agente_industrial_xp.py`**, porque o agente já expõe os seletores
absolutos necessários:

```text
PRESS_LEFT  → TOP
PRESS_DOWN  → SIDE
PRESS_RIGHT → MID
```

A regra de manutenção continua válida: se o arquivo do agente for alterado no
futuro, a cópia no Windows XP precisa ser atualizada manualmente.

---

## Estado operacional em 06/10/2026 — V5.3 aguardando atualização no XP

O agente V5.2 foi atualizado manualmente no Windows XP e validado pelo operador:
os comandos enviados pelo ODIN para `LEFT`, `DOWN` e `RIGHT` alteraram
corretamente a iluminação da AOI.

Após esse teste foi identificado que o hook do XP ainda não devolvia ao ODIN as
setas pressionadas fisicamente no próprio teclado da AOI. Por isso a referência
do GitHub foi evoluída para:

```text
V5.3 - FULL DUPLEX C/ KERNEL HOOK + TELEMETRIA DE SETAS
```

A V5.3 mantém todos os comandos da V5.2 e acrescenta o retorno XP → ODIN:

```text
seta ← física/injetada → CMD_TOP
seta ↓ física/injetada → CMD_SIDE
seta → física/injetada → CMD_MID
```

**Estado atual:** o GitHub está em V5.3, mas essa nova versão precisa ser copiada
manualmente para o Windows XP e o agente precisa ser reiniciado antes da
telemetria das setas passar a funcionar na AOI.

Comandos aceitos pelo servidor do agente na porta `5000`:

```text
PRESS_0     → tecla 0
PRESS_1     → tecla 1
PRESS_LEFT  → seta para a esquerda
PRESS_DOWN  → seta para baixo
PRESS_RIGHT → seta para a direita
```

Na AOI atual, as setas selecionam as iluminações:

```text
← LEFT  → TOP
↓ DOWN  → SIDE
→ RIGHT → MID
```

Esse suporte às três setas é o pré-requisito operacional para a próxima melhoria
do ODIN: capturar a **mesma peça** em `SIDE`, `TOP` e `MID` quando a categoria
for de excesso de adesivo, permitindo um julgamento mult-iluminação.

> **Importante:** a sincronização acima descreve o estado confirmado em
> 06/10/2026. A regra de manutenção continua válida: qualquer alteração futura no
> arquivo do GitHub exige nova cópia/atualização manual no Windows XP antes de
> entrar em operação.

---


## Onde o agente realmente roda

O agente é executado **manualmente na máquina Windows XP da AOI**.

Caminho atualmente utilizado no Windows XP:

```text
C:\Documents and Settings\CCC\My Documents\VisionX Neural\Agente\agente_industrial_xp.py
```

Ambiente conhecido:

- Sistema operacional da AOI: **Windows XP**.
- Python disponível no XP: **Python 3 compatível com o ambiente legado**.
- O código atual foi escrito para compatibilidade com **Python 3.4**.
- O agente é iniciado manualmente no XP.
- O computador Windows XP e o computador moderno não dependem de internet para se comunicar.
- A comunicação entre os dois computadores acontece pela rede Ethernet/TCP-IP.

---

## Endereços atualmente utilizados

### Computador novo / VisionX

```text
169.254.87.66
```

### Computador Windows XP / AOI

```text
169.254.95.200
```

Os dois computadores conseguem se comunicar diretamente pela rede local e já respondem a `ping`.

---

## Papel do `agente_industrial_xp.py`

O agente é a ponte entre a AOI legada e o VisionX.

Ele executa três funções principais.

### 1. Captura e envio da imagem da AOI

O agente monitora a tela do Windows XP procurando os gatilhos visuais configurados.

Quando o gatilho é detectado:

1. captura um recorte da tela;
2. salva temporariamente o bitmap;
3. comprime a imagem com `zlib`;
4. abre uma conexão TCP com o computador do VisionX;
5. envia o tamanho do pacote em um cabeçalho de 16 bytes;
6. envia a imagem comprimida.

Destino atual:

```text
VisionX: 169.254.87.66
Porta: 5001
```

Fluxo:

```text
Windows XP / AOI
169.254.95.200
        │
        │ imagem comprimida via TCP
        ▼
VisionX
169.254.87.66:5001
```

---

### 2. Recebimento de comandos do VisionX

O agente mantém um servidor TCP no Windows XP:

```text
Porta 5000
```

O VisionX pode enviar:

```text
PRESS_0
PRESS_1
PRESS_LEFT
PRESS_DOWN
PRESS_RIGHT
```

O agente converte esses comandos em pressionamentos reais de teclado no Windows XP:

```text
PRESS_0     → tecla 0 → OK / Falha Falsa
PRESS_1     → tecla 1 → NG / Defeito Real
PRESS_LEFT  → seta ← → iluminação TOP
PRESS_DOWN  → seta ↓ → iluminação SIDE
PRESS_RIGHT → seta → → iluminação MID
```

Fluxo:

```text
VisionX
        │
        │ PRESS_0 / PRESS_1 / PRESS_LEFT / PRESS_DOWN / PRESS_RIGHT
        ▼
Windows XP:5000
        │
        ▼
win32api.keybd_event(...)
        │
        ├── 0     = OK
        ├── 1     = NG
        ├── LEFT  = TOP
        ├── DOWN  = SIDE
        └── RIGHT = MID
```

---

### 3. Captura global do teclado físico do operador

O agente instala um hook global de teclado no Windows XP.

Na V5.3 ele intercepta:

```text
0
1
Numpad 0
Numpad 1
←
↓
→
```

Quando o operador — ou o próprio ODIN por `keybd_event` — aciona:

```text
0 → CMD_OK
1 → CMD_NG
← → CMD_TOP
↓ → CMD_SIDE
→ → CMD_MID
```

o agente abre uma conexão com:

```text
169.254.87.66:5001
```

e informa ao VisionX a decisão humana.

Portanto a comunicação é bidirecional:

```text
XP → VisionX

0 → CMD_OK → OK
1 → CMD_NG → NG
← → CMD_TOP → TOP
↓ → CMD_SIDE → SIDE
→ → CMD_MID → MID


VisionX → XP

OK → PRESS_0 → tecla 0
NG → PRESS_1 → tecla 1
```

## Atalhos locais no VisionX

Quando uma decisão humana estiver disponível no próprio VisionX:

```text
0 / Numpad 0 → botão OK → PRESS_0 → tecla 0 na AOI → próxima imagem
1 / Numpad 1 → botão NG → PRESS_1 → tecla 1 na AOI → próxima imagem
```

Os atalhos do VisionX reutilizam exatamente os mesmos botões e travas da interface.
Eles não ignoram estados de segurança: se OK/NG estiver indisponível para o ciclo
atual, pressionar 0/1 não força uma decisão.

Essa função é implementada no computador novo. A referência atual do agente no
GitHub é V5.3; ela mantém `PRESS_0`, `PRESS_1`, `PRESS_LEFT`,
`PRESS_DOWN` e `PRESS_RIGHT`. O último estado operacional confirmado pelo
operador permanece V5.2 no XP até nova confirmação de atualização manual para
V5.3.

## Automação de iluminação para adesivo no ODIN

A automação de captura `SIDE/TOP/MID` foi implementada no computador novo e
**não exige um novo comando no agente XP**. Ela reutiliza os seletores que o
agente já aceita na porta `5000`.

Sequência enviada pelo ODIN:

```text
SIDE inicial já recebido
        ↓
PRESS_LEFT  → TOP
        ↓
ODIN aguarda a próxima foto enviada pelo agente
        ↓
PRESS_RIGHT → MID
        ↓
ODIN aguarda a próxima foto enviada pelo agente
        ↓
PRESS_DOWN  → restaura SIDE
```

O agente continua responsável por monitorar o gatilho visual e enviar as imagens
pela porta `5001`. A automação do ODIN não cria um protocolo paralelo de
imagem e não solicita uma captura por um novo comando: ela troca a iluminação e
aguarda o próximo frame normal do vigia do XP.

A pausa de aproximadamente 3 segundos existente no `loop_vigia_tela()` do
agente permanece inalterada. Por isso o ODIN usa timeout de 8 segundos por
iluminação e permite uma única repetição do mesmo seletor absoluto se a foto não
chegar.

A V5.3 é útil porque devolve `CMD_TOP/CMD_SIDE/CMD_MID` para telemetria visual,
mas a sequência automática de captura depende principalmente dos comandos
`PRESS_LEFT/PRESS_RIGHT/PRESS_DOWN`, já existentes desde a V5.2 validada.

Em 06/10/2026, o operador confirmou em teste real que a automação do ODIN
conseguiu trocar TOP/MID, receber as fotos correspondentes e restaurar SIDE com
o agente operacional existente. A etapa seguinte passa a ocorrer inteiramente
no computador novo: cada frame recebido é analisado pelos especialistas de forma
independente por iluminação. Isso também não exige novo protocolo ou alteração
no agente XP.

Nenhuma alteração foi feita em `agente_industrial_xp.py` nesta etapa de
automação. Portanto, se o XP já possui uma versão que aceita os três comandos de
seta, não é necessário substituir novamente o agente apenas para esta mudança do
ODIN.

## Regra do ciclo rápido após julgamento

Quando o operador julga uma imagem recebida pela rede com `0 = OK` ou
`1 = NG`, a decisão produtiva deve terminar antes das tarefas de persistência.

Fluxo obrigatório no VisionX:

```text
imagem A analisada
    ↓
operador pressiona 0 ou 1
    ↓
VisionX envia PRESS_0 / PRESS_1 quando a decisão veio do computador novo
    ↓
VisionX registra a decisão em memória de trabalho
    ↓
VisionX limpa imediatamente a imagem e os painéis da captura A
    ↓
VisionX libera o gate para a próxima imagem da AOI
    ↓
VisionX mostra "Aguardando próxima imagem da AOI"
    ↓
persistência JSON/auditoria + atualização KNN continuam em background
```

### Regra de arquitetura

Não reintroduzir `DatasetManager.save_sample()` nem
`orchestrator.reload_memory()` no caminho crítico anterior à liberação do
gate. Gravação em disco, auditoria e recarga da memória são tarefas de
background e não podem manter uma peça já julgada ocupando a interface.

A fila de persistência é serial, preservando a ordem das decisões humanas. A
recarga do KNN usa troca atômica das listas de memória para que uma nova análise
não observe uma memória parcialmente recarregada.

### Estado visual esperado

Após `0` ou `1` em uma captura de rede já analisada:

- a captura anterior deve desaparecer da área de inspeção;
- OK/NG e descarte ficam indisponíveis até a próxima análise;
- o status deve indicar que o VisionX está aguardando a próxima imagem da AOI;
- o receptor de rede deve ficar livre para receber a próxima peça sem esperar
  gravação JSON, imagens de auditoria ou varredura KNN.

## Arquivo visual NG opcional no VisionX

O computador novo possui um toggle chamado:

```text
Salvar imagens NG
```

Estado padrão ao iniciar o ODIN:

```text
ATIVADO
```

O operador pode desativar o toggle manualmente durante a sessão. Quando
desativado, nenhuma cópia visual adicional é criada.

Quando ativado, toda **decisão final NG** de uma captura recebida do Windows XP
— humana ou automática já autorizada pelas regras de produção — gera uma cópia
em:

```text
public/ng_archive/
```

A imagem arquivada deve ser **exatamente o mesmo frame completo do Windows XP**
que o botão `Copiar imagem` disponibiliza naquele evento. Os dois recursos
usam a mesma fonte interna e a mesma validação de `event_id`.

Não usar `current_ng`, ROI, recorte de teste ou qualquer outra imagem como
fallback. Se o frame XP do evento atual não estiver preservado ou se o
`event_id` não coincidir com o diagnóstico atual, a evidência NG não é salva.
Isso evita associar ao julgamento uma imagem diferente da que o operador pode
copiar para auditoria.

Formato do nome:

```text
YYYY-MM-DD_HHmm_CATEGORIA.png
```

Exemplo:

```text
2026-10-02_0811_DESLOCADO.png
```

Esse arquivo é somente evidência visual. Ele é independente de
`public/dataset/`, não alimenta o KNN, não altera protótipos e não muda o
julgamento da IA. A fonte compartilhada fica em
`src/services/network_xp_frame.py`.

A gravação é feita em fila de background. Portanto, salvar a evidência NG não
deve bloquear o comando `PRESS_1`, a limpeza da captura julgada nem a
liberação do gate para a próxima imagem da AOI.

Essa função existe apenas no VisionX do computador novo e **não exige alteração
do agente industrial no Windows XP**.


## Arquivo visual OK opcional no VisionX

O computador novo também possui um toggle chamado:

```text
Salvar imagens OK
```

Ele aparece imediatamente abaixo de `Salvar imagens NG` e inicia:

```text
ATIVADO
```

Quando ativado, um julgamento humano `OK` salva uma evidência em:

```text
public/ok_archive/
```

São considerados julgamentos humanos:

- botão/atalho do próprio ODIN;
- `CMD_OK` recebido do teclado físico do Windows XP.

Decisões automáticas de Produção não geram arquivo OK.

A imagem salva é exatamente a mesma evidência completa disponível em
`Copiar imagem` para o evento atual. Isso vale tanto para frame recebido do XP
quanto para uma captura local MSS. O `event_id` é usado para impedir
duplicação e mistura entre ciclos.

O formato do nome é o mesmo usado no arquivo NG:

```text
DDdMMmAAAA_HHhMMminSSsmmmms_CATEGORIA.png
```

A gravação é assíncrona e não participa do dataset/KNN nem altera a decisão.

Esta funcionalidade também existe somente no computador novo e **não exige
alterar manualmente o `agente_industrial_xp.py` no Windows XP**.



### Copiar debug / Copiar imagem e captura local MSS

Os botões de diagnóstico do ODIN não são mais exclusivos da origem XP.

Quando a captura vem do Windows XP, eles continuam associados ao frame recebido
pela rede. Quando o operador usa **Capturar nova peça (descarta a atual)** e o
MSS encontra a AOI localmente, o ODIN preserva o frame completo MSS utilizado
naquela análise e disponibiliza:

- `Copiar debug`;
- `Copiar imagem`.

A origem fica identificada no relatório. Essa ampliação é implementada somente
no computador novo e **não exige qualquer alteração no agente Windows XP**.

### Gargalo ainda existente no agente XP V5.2

O agente operacional documentado ainda contém:

```python
print("-> Imagem enviada com sucesso. Pausa de 3s...")
time.sleep(3)
```

O VisionX mantém `STABLE_REQUIRED_FRAMES = 2` como proteção contra telas em
transição. Portanto a pausa fixa de 3 segundos do agente pode continuar
adicionando latência entre os dois frames necessários para confirmar uma nova
captura.

**Esta etapa de otimização não altera o agente XP.** A remoção ou redução dessa
pausa deve ser tratada separadamente, medida na AOI real e exigirá atualizar
manualmente o arquivo operacional no Windows XP.

---

# Regra de manutenção

## O GitHub não atualiza automaticamente o Windows XP

A cópia deste agente registrada no projeto serve para:

- consulta;
- auditoria;
- entendimento da integração;
- comparação de versões;
- planejamento de alterações;
- recuperação do código caso o arquivo operacional seja perdido.

Ela **não deve ser tratada como deploy automático**.

Se alguém modificar no GitHub:

```text
agente_industrial_xp.py
```

isso não modifica o arquivo real em:

```text
C:\Documents and Settings\CCC\My Documents\VisionX Neural\Agente\agente_industrial_xp.py
```

Para a alteração entrar em operação, deve ser solicitada uma atualização manual no computador XP.

Sempre que uma mudança futura depender do agente, informar explicitamente:

> **Esta alteração exige atualizar manualmente o `agente_industrial_xp.py` utilizado na máquina Windows XP da AOI. Alterar somente a referência no GitHub não muda o agente que está em execução.**

---

# Transferência de arquivos entre Windows XP e computador novo sem internet ou pendrive

## Cenário

Quando houver:

- um computador Windows XP;
- um computador Windows 10/novo;
- nenhum acesso a pendrive;
- nenhuma internet;
- os dois computadores conectados à mesma rede Ethernet;
- comunicação IP funcionando;
- Python 3 disponível no Windows XP;

é possível transferir arquivos diretamente por TCP/IP usando o servidor HTTP simples do Python.

Exemplo atual:

```text
Computador novo: 169.254.87.66
Windows XP:      169.254.95.200
```

---

## Trazer um arquivo do Windows XP para o computador novo

Exemplo de arquivo:

```text
agente_industrial_xp.py
```

Local no Windows XP:

```text
C:\Documents and Settings\CCC\My Documents\VisionX Neural\Agente
```

### 1. Abrir o Prompt de Comando no Windows XP

Pressionar:

```text
Win + R
```

Digitar:

```text
cmd
```

### 2. Entrar na pasta do agente

No CMD do Windows XP:

```cmd
cd /d "C:\Documents and Settings\CCC\My Documents\VisionX Neural\Agente"
```

### 3. Iniciar um servidor HTTP temporário

```cmd
python -m http.server 8000
```

A janela deverá mostrar algo semelhante a:

```text
Serving HTTP on 0.0.0.0 port 8000 ...
```

### 4. No computador novo

Abrir no navegador:

```text
http://169.254.95.200:8000/
```

A pasta compartilhada temporariamente pelo XP será exibida.

Selecionar:

```text
agente_industrial_xp.py
```

e salvar/copiar o arquivo para o computador novo.

### 5. Encerrar o compartilhamento

Quando terminar, voltar ao CMD do Windows XP e pressionar:

```text
Ctrl + C
```

O servidor HTTP temporário será encerrado.

---

## Enviar uma versão atualizada do computador novo para o Windows XP

Quando uma mudança no agente tiver sido feita no computador novo/GitHub e precisar ser instalada manualmente no XP, pode-se inverter o fluxo.

No computador novo, abrir um terminal na pasta que contém a nova versão:

```powershell
python -m http.server 8000
```

No Windows XP, abrir o navegador e acessar:

```text
http://169.254.87.66:8000/
```

Baixar a nova versão do arquivo e substituir manualmente:

```text
C:\Documents and Settings\CCC\My Documents\VisionX Neural\Agente\agente_industrial_xp.py
```

Antes de substituir, é recomendado manter uma cópia de segurança da versão operacional anterior.

Depois da substituição:

1. encerrar a instância antiga do agente;
2. iniciar manualmente o novo `agente_industrial_xp.py`;
3. confirmar que o agente abriu a porta 5000;
4. confirmar que continua enviando imagens para a porta 5001;
5. testar `0 = OK`;
6. testar `1 = NG`.

---

# Código-base atual do agente no Windows XP

Abaixo está a versão informada como base operacional atual.

> **Atenção:** este bloco é documentação. Ele não substitui automaticamente o arquivo que está no Windows XP.

```python
# agente_industrial_xp.py (V5.3 - FULL DUPLEX C/ KERNEL HOOK + TELEMETRIA DE SETAS: COMPATIVEL PYTHON 3.4)
# Teste de envio
import socket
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


def capturar_recorte():
    hdesktop = win32gui.GetDesktopWindow()
    desktop_dc = win32gui.GetWindowDC(hdesktop)
    img_dc = win32ui.CreateDCFromHandle(desktop_dc)
    mem_dc = img_dc.CreateCompatibleDC()

    screenshot = win32ui.CreateBitmap()
    screenshot.CreateCompatibleBitmap(img_dc, CROP_LARGURA, CROP_ALTURA)
    mem_dc.SelectObject(screenshot)

    mem_dc.BitBlt(
        (0, 0),
        (CROP_LARGURA, CROP_ALTURA),
        img_dc,
        (0, 0),
        win32con.SRCCOPY,
    )

    caminho_temp = os.path.join(tempfile.gettempdir(), "aoi_trigger.bmp")
    screenshot.SaveBitmapFile(mem_dc, caminho_temp)

    mem_dc.DeleteDC()
    win32gui.DeleteObject(screenshot.GetHandle())
    win32gui.ReleaseDC(hdesktop, desktop_dc)

    with open(caminho_temp, "rb") as f:
        return zlib.compress(f.read())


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

            if comando == "PRESS_0":
                apertar_tecla_fisica("0")
            elif comando == "PRESS_1":
                apertar_tecla_fisica("1")
            elif comando == "PRESS_LEFT":
                apertar_tecla_fisica("LEFT")
            elif comando == "PRESS_DOWN":
                apertar_tecla_fisica("DOWN")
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
    while True:
        if check_trigger():
            print("!!! GATILHO DETECTADO - ENVIANDO FOTO PARA IA !!!")
            try:
                servidor_ia = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                servidor_ia.settimeout(5.0)
                servidor_ia.connect((IP_IA, PORTA_IA))

                dados_zip = capturar_recorte()

                servidor_ia.send(
                    str(len(dados_zip)).ljust(16).encode('utf-8')
                )
                servidor_ia.sendall(dados_zip)
                servidor_ia.close()

                print("-> Imagem enviada com sucesso. Pausa de 3s...")
                time.sleep(3)

            except Exception as e:
                print(
                    "-> Erro: PC moderno nao respondeu "
                    "(Porta 5001). {0}".format(e)
                )

        time.sleep(0.1)


def iniciar_agente():
    print("==========================================")
    print(">>> AGENTE VISIONX V5.3 - FULL DUPLEX (KERNEL HOOK + TELEMETRIA DE SETAS)")
    print(">>> Monitorando Tela, Rede e Teclado Fisico (Global)...")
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
```

---

# Checklist para futuras alterações no agente

Antes de considerar uma mudança concluída:

- [ ] Confirmar que a alteração foi feita na cópia de referência/documentação.
- [ ] Informar ao usuário que o Windows XP não é atualizado automaticamente.
- [ ] Transferir a nova versão manualmente para o XP.
- [ ] Manter backup da versão anterior.
- [ ] Reiniciar o agente manualmente no Windows XP.
- [ ] Confirmar comunicação XP → VisionX pela porta 5001.
- [ ] Confirmar comunicação VisionX → XP pela porta 5000.
- [ ] Testar tecla física `0` no XP e confirmar `OK` no VisionX.
- [ ] Testar tecla física `1` no XP e confirmar `NG` no VisionX.
- [ ] Testar comando do VisionX `PRESS_0` e confirmar tecla `0` no XP.
- [ ] Testar comando do VisionX `PRESS_1` e confirmar tecla `1` no XP.
- [ ] Testar `PRESS_LEFT` e confirmar seta `←` / iluminação `TOP`.
- [ ] Testar `PRESS_DOWN` e confirmar seta `↓` / iluminação `SIDE`.
- [ ] Testar `PRESS_RIGHT` e confirmar seta `→` / iluminação `MID`.
- [ ] Pressionar fisicamente `←` no XP e confirmar `CMD_TOP` no ODIN.
- [ ] Pressionar fisicamente `↓` no XP e confirmar `CMD_SIDE` no ODIN.
- [ ] Pressionar fisicamente `→` no XP e confirmar `CMD_MID` no ODIN.
- [ ] Confirmar que o card fixo de iluminação acompanha TOP/SIDE/MID.
- [ ] Confirmar que o feedback temporário mostra a seta recebida sem duplicar o eco do comando enviado pelo ODIN.

---

## Resumo operacional

```text
ARQUIVO OPERACIONAL REAL:
C:\Documents and Settings\CCC\My Documents\VisionX Neural\Agente\agente_industrial_xp.py

WINDOWS XP:
169.254.95.200

VISIONX / PC NOVO:
169.254.87.66

XP → VisionX:
porta 5001
imagem + CMD_OK / CMD_NG / CMD_TOP / CMD_SIDE / CMD_MID

VisionX → XP:
porta 5000
PRESS_0 / PRESS_1 / PRESS_LEFT / PRESS_DOWN / PRESS_RIGHT

0 = OK / FALHA FALSA
1 = NG / DEFEITO REAL
LEFT = TOP
DOWN = SIDE
RIGHT = MID

STATUS 06/10/2026:
agente operacional do XP = agente_industrial_xp.py V5.2 da branch central
```

A cópia registrada no GitHub é referência de engenharia. O arquivo em execução na AOI continua sendo o arquivo local do Windows XP e só muda após atualização manual.


## Feedback visual no ODIN para teclas 0/1

O computador novo exibe um feedback visual temporário quando recebe uma decisão manual:

```text
0 → OK
1 → NG
```

Isso vale tanto para os atalhos locais do ODIN quanto para `CMD_OK/CMD_NG` enviados pelo hook global do teclado no Windows XP.

O feedback é implementado somente no computador novo em `src/ui/decision_key_feedback.py`. Ele aparece no canto inferior direito da interface, usa o mesmo visual escuro/amarelo do ODIN e acrescenta verde para OK ou vermelho para NG. Ele não altera os pacotes de rede, as portas, `PRESS_0/PRESS_1`, `CMD_OK/CMD_NG` nem a lógica do agente.

Portanto, **esta funcionalidade não exige atualizar manualmente o `agente_industrial_xp.py` no Windows XP**.


## 09/10/2026 — Captura XP acelerada e isolada no Modo Sombra

- O agente XP aceita `VISIONX_SHADOW_ON` / `VISIONX_SHADOW_OFF` na porta TCP 5000 e confirma com `ACK_SHADOW_ON` / `ACK_SHADOW_OFF`. Nenhum deles é uma tecla 0/1.
- Quando o ODIN está em **Modo Sombra**, o agente reduz a pausa posterior a cada imagem de **3,0 s para 0,18 s**. Nos modos Teste e Produção, permanece **3,0 s**. Isso altera apenas o intervalo de envio, não o classificador, OCR, julgamento, corte da imagem nem a estabilidade obrigatória de dois frames no receptor.
- A ativação usa lease de **25 s** renovado pelo ODIN a cada **8 s**, somente em Sombra. Se o ODIN cair/desconectar, o XP retorna automaticamente à pausa convencional. O comando OFF também restaura imediatamente a pausa convencional.
- Compatibilidade: um agente XP anterior ignora o novo comando; nesse caso as análises continuam funcionando, mas a pausa rápida **não** entra em operação. A confirmação ACK é necessária para considerar a ativação real.
- **Instalação manual obrigatória:** atualizar `agente_industrial_xp.py` no computador AOI Windows XP e reiniciar o agente. Atualizar somente o GitHub não instala nada no XP. Validar primeiro com uma peça supervisionada, conferindo se as duas imagens estáveis são realmente da mesma iluminação.
- **Meta 2–3 s ainda não validada fisicamente.** Cronometrar XP→rede→SIDE/TOP/MID→veredito na fábrica; a latência real depende também de atualização da AOI, OCR, inferência e rede.

A partir do primeiro pacote de rede recebido, o receptor anuncia o IP do XP. Assim o ODIN ativa Sombra **antes de completar a dupla de frames estáveis**. Quando o agente estiver na pausa original, o comando ON desperta a espera atual e aplica um intervalo de estabilização (0,18 s). Isso reduz o gargalo inicial sem eliminar a validação de dois frames no VisionX.


## 13/10/2026 — Captura rápida XP em Sombra, Teste e Produção

O ODIN passa a solicitar o **mesmo intervalo rápido de 0,18 s** do agente XP nos três modos. Os nomes `VISIONX_SHADOW_ON/OFF`, `ACK_SHADOW_ON/OFF` e o lease de 25 s, renovado a cada 8 s, são mantidos **por compatibilidade** com o agente já atualizado: o protocolo só controla a frequência de envio de fotos, **não** o modo de julgamento ou a permissão para pressionar 0/1.

- **Modo Sombra**: mantém captura visual reduzida, rótulo humano e bloqueio de 0/1 gerado pelo ODIN.
- **Modo Teste**: mantém interface completa e confirmação manual, além de PNGs de debug e geometria; a única alteração é captura mais frequente e OCR da SIDE reutilizado em TOP/MID da mesma peça.
- **Modo Produção**: mantém interface completa, veredito fundido SIDE/TOP/MID, apresentação com scroll, tempo de observação, tecla Space, regras de confiança e política anterior de 0/1. Reduzir intervalo XP **não** encurta a apresentação de segurança ou autoriza novo julgamento autônomo.
- O receptor principal continua exigindo dois frames estáveis. Capturas TOP/MID permanecem no mesmo `event_id` e não devem passar para outra peça.
- Se não houver ACK, permanece o comportamento legado de 3,0 s. Atualizar o repositório no computador moderno não instala o arquivo `agente_industrial_xp.py` no XP; instalar/reiniciar o agente manualmente.
- Medir separadamente **tempo de aquisição**, **tempo de classificação** e **tempo até envio de 0/1**. Meta de 2–3 s permanece não comprovada na linha. Validar troca de iluminação e rótulos reais antes de uso autônomo.

**Proteção de estabilidade (13/10/2026):** antes de enviar LEFT/RIGHT para TOP/MID, a automação arma o receptor para aquela iluminação. O receptor ignora frames que cheguem nos primeiros 0,35 s após a solicitação e entrega no máximo um frame após receber **duas imagens estáveis consecutivas** da luz solicitada. Repetição, aborto e encerramento reiniciam o estado. Trata-se de uma defesa temporal/visual, não uma confirmação elétrica da luz; a validação física continua obrigatória.


## 30/10/2026 — Pré-captura SIDE por peça e notificações de setas

**Fluxo de imagens XP nos três modos (Teste, Sombra, Produção):**

1. Ao receber o primeiro payload de um novo ciclo de inspeção,
   `NetworkReceiver` não o encaminha à CNN/KNN ou ao painel:
   solicita ao `ControlPanel` um `PRESS_DOWN` pelo canal XP:5000.
2. A solicitação usa token por ciclo; respostas Qt antigas são ignoradas.
   Falha no envio mantém o gate de recepção bloqueado e programa retry;
   nunca classifica aquele payload como SIDE.
3. Quando o envio TCP retorna sucesso, espera **350 ms** de acomodação
   e somente então aceita frames novos. Ainda exige os **2 frames
   estáveis consecutivos** já obrigatórios para a imagem principal.
   Não envia 0/1 nem transforma frames auxiliares TOP/MID em novas peças.
4. Em cada novo ciclo liberado, o pré-comando SIDE é rearmado. Isso vale
   inclusive após encerramento precoce apenas na SIDE, sem entrar na
   automação TOP/MID. Os `PRESS_LEFT/PRESS_RIGHT/PRESS_DOWN` da
   automação multilight original continuam existindo.
5. O debug XP registra `transport.side_preflight` com request_id,
   comando, resultado de transmissão e espera, separadamente dos
   resultados de IA.
6. O overlay de teclas exibe as setas automáticas LEFT/TOP, RIGHT/MID,
   DOWN/SIDE e o DOWN de pré-captura, identificando a fonte
   `AUTOMACAO ODIN`. Para setas não há supressão temporal de eventos
   iguais. Notificações de teclas 0/1 recebidas do XP aparecem como
   eventos de teclado mesmo quando o gate não as autoriza a julgar.

**Limite técnico:** repetição da tecla DOWN é idempotente enquanto o
software da AOI respeitar esse mapeamento, mas `sendall()` do Windows
novo **não fornece confirmação de tecla executada ou indicação elétrica
da iluminação física**. O pré-comando + estabilização melhora a
sincronização, porém não estabelece certeza absoluta de que o hardware
está em SIDE. Uma confirmação fechada exigiria ACK de execução no agente
instalado no XP e, idealmente, leitura confiável do estado/saída da AOI.
Essa alteração não modifica o agente XP; requer somente atualizar o
ODIN no computador moderno. Validar com operador e XP isolado antes de
qualquer retorno à liberação autônoma.

### Ajuste de ordem — pré-comando antes do primeiro frame

Na identificação inicial do XP, o `ControlPanel` chama
`NetworkReceiver.prime_side_preflight(ip)` antes da negociação de taxa:
o pedido `PRESS_DOWN` ocorre sem precisar receber um PNG completo.
Depois de um julgamento ou descarte de peça recebida pela rede,
`network_image_cycle_gate._release_cycle` libera o gate e solicita
imediatamente um novo `PRESS_DOWN`, antes de aguardar o próximo frame.
A lógica anterior de disparar o preflight pelo primeiro payload é
mantida como **fallback** caso o IP ainda não esteja disponível, ocorra
erro de envio ou o comando não tenha sido solicitado a tempo.

A máquina de estados permanece única (token por ciclo, espera de 350 ms,
dois frames estáveis, descarte de fotos anteriores à confirmação, retry,
invalidação de respostas tardias e isolamento de TOP/MID auxiliares).
Uma solicitação repetida no mesmo ciclo não duplica a tecla. Em falha de
TCP, o sistema continua sem encaminhar imagem à análise.

A nova ordem vale para o fluxo de rede em Teste, Sombra e Produção.
Não altera o comando 0/1 nem o programa instalado no XP. A confirmação
de transporte não comprova, por si só, que a iluminação real é SIDE;
validar com XP isolado antes do uso em linha.

Testes: `tests/test_side_preflight.py`,
`tests/test_lighting_status_feedback.py`,
`tests/test_decision_key_feedback.py` e workflow
`XP SIDE Preflight and Key Feedback`.


## 30/10/2026 — Sincronizacao real de SIDE: TOP inicial nao pode virar SIDE por suposicao

**Defeito operacional reportado:** a AOI pode iniciar a próxima inspeção ainda em TOP.
No fluxo antigo, o ODIN enviava `PRESS_DOWN` e considerava `sendall()`
como sucesso, sem saber se a tecla foi efetivamente pressionada. Os dois
frames estaveis podiam pertencer a TOP, originando `TOP-TOP-MID` e
rejeicao preventiva equivocada.

**Protocolo do agente XP atualizado (instalacao MANUAL obrigatoria):**

- `PRESS_DOWN_SYNC` na porta TCP 5000: o agente serializa capturas da
  tela com o comando da tecla, pressiona e solta DOWN, aguarda 350 ms
  para a AOI atualizar a imagem e responde `ACK_SIDE_KEYUP`. O ACK
  so e enviado depois de `keybd_event` e da acomodacao.
- O ODIN exige esse ACK **antes de liberar qualquer imagem principal**.
  Ausencia de ACK/timeout/erro de rede bloqueia o ciclo e retenta;
  nao produz `NG PREVENTIVO` a partir de imagem sem SIDE confirmada.
- O DOWN antecipado ao detectar o XP e ao liberar o ciclo anterior continua,
  mas **a primeira imagem observada do novo evento e descartada**,
  mesmo com ACK inicial. Ela dispara outro `PRESS_DOWN_SYNC`, para
  recuperar a SIDE caso a AOI tenha voltado a TOP entre os comandos.
  O ODIN so encaminha frames posteriores ao segundo ACK, nova
  acomodacao de 350 ms e dois frames estaveis.
- O debug de recepcao informa `agent_keyup_ack`, `first_frame_discarded`
  e `changed_after_down`. A diferenca visual e diagnostica: quando
  o primeiro frame ja estava em SIDE, um DOWN repetido pode manter
  os pixels iguais. A autorizacao da sequencia continua baseada no
  protocolo confirmado, nao em supor que todo frame seja SIDE.
- TOP/MID auxiliares, modos Teste/Sombra, reanalise do XP, julgamentos
  0/1 e politicas de CNN/KNN sao preservados.

**Implantacao:** atualizar a branch `central` no computador moderno;
copiar manualmente o `agente_industrial_xp.py` atualizado para
`C:\Documents and Settings\CCC\My Documents\VisionX Neural\Agente\`
no XP, substituindo a copia do agente e reiniciando o processo.
Nao ativar a linha com o cliente novo e agente antigo: o XP antigo
ignora `PRESS_DOWN_SYNC`, nao devolve `ACK_SIDE_KEYUP`, e o
gate de recepcao ficara bloqueado propositalmente.

**Limite:** ACK de `keybd_event` prova que o agente executou o
acionamento da tecla, mas nao certifica eletricamente que o hardware
da AOI mudou para SIDE. Validar com fotos reais TOP/SIDE e XP isolado,
inclusive quando o programa da AOI muda a luz depois do comando.


## 03/11/2026 — Reanálise da mesma anomalia após Descartar captura sem 0/1

**Modo Teste e Modo Produção:** quando uma captura de rede XP já
foi analisada, mas o operador ainda não julgou a peça com 0/OK ou
1/NG, o botão comum **Descartar captura** limpa o resultado atual,
cancela qualquer apresentação automática pendente e **arma
automaticamente uma nova oportunidade de analisar a mesma anomalia
visual**, ainda que o XP mantenha a tela praticamente idêntica.

- A exceção é consumida na **primeira reserva** do receptor, não por
  uma janela de tempo; continua a exigir captura SIDE correta,
  estabilidade de **dois frames**, validação AOI/epicentro e
  processamento completo da mesma peça em novo ciclo/event_id.
- Se o operador descartar a segunda análise sem 0/1, pode reanalisar
  novamente pelo mesmo procedimento. Cada descarte autoriza apenas
  uma nova reserva, sem desativar globalmente a deduplicação.
- **Julgamento efetivado 0/1** encerra o ciclo e não arma repetição
  da mesma imagem. Descarte durante envio XP em curso continua
  bloqueado; botão de reinspeção explícita de Produção permanece
  compatível.
- Captura ainda não analisada, modo Sombra, dados locais MSS e tela
  rejeitada como inválida não recebem a exceção. O descarte não gera
  0/1, memória supervisionada, registro de decisão ou treinamento.
- Não mudar modelo CNN/KNN, políticas de veredito nem agente XP.
  O pré-disparo existente de DOWN continua sendo utilizado ao
  liberar o ciclo. Verificar no XP isolado para confirmar que um
  frame idêntico reaparece como nova análise, sem avançar a peça.

## 04/11/2026 — Reanalisar XP com novo julgamento e treinamento

Em **Modo Teste** e **Modo Produção**, o botão **Reanalisar XP**
permite repetir uma anomalia recebida da rede, inclusive após um
julgamento 0/OK ou 1/NG já transmitido. O receptor exige nova captura
SIDE, dois frames estáveis, validade AOI/epicentro e novo event_id,
sem desativar globalmente a deduplicação.

- **Antes de julgar:** descarta a inspeção pendente e arma a próxima
  recepção igual como novo ciclo normal. Descarte válido também pode
  armar automaticamente uma recepção igual.
- **Depois de julgar:** o botão arma uma única repetição da última
  imagem XP aceita. Se a assinatura for a mesma, o novo evento
  **pode ser julgado de novo com um segundo 0/1 transmitido ao XP**,
  seja manualmente em Teste, seja pelo fluxo de Produção.
- **Correção humana:** após a segunda transmissão, o rótulo OK ou NG
  vira uma nova fonte humana com data e event_id próprios na memória
  persistente. O dataset registra o segundo julgamento sem duplicar
  imagens pesadas iguais; CNN online elegível pode retreinar com o
  rótulo atualizado, sujeita às validações de promoção.
- **Imagem diferente:** é uma peça nova, sem a marca de reinspeção
  da anterior. Cada ciclo mantém defesa contra comandos atrasados,
  mesma geração e apenas uma transmissão 0/1 por julgamento.
- **Sem conexão XP:** uma reinspeção manual não registra novo
  treinamento como se o segundo comando tivesse sido transmitido.

O botão não restaura um frame que desapareceu do Windows XP.
A imagem precisa reaparecer pela rede e voltar a ser validada.
A cópia `agente_industrial_xp.py` **não precisa ser alterada** para
essa mudança: o protocolo PRESS_0/PRESS_1 e a captura já existem.
O agente XP e a saída física devem ser testados **isoladamente**:
um segundo comando pode avançar o processo físico novamente.


## 26/11/2026 — Diagnostico SIDE para test_rede_neural

A referencia do agente agora oferece instrumentacao local opt-in com
`VISIONX_XP_TIMING=1`. Python 3.4, mesmas portas e mensagens. O comando
PRESS_DOWN_SYNC conserva lock durante DOWN, keyup, 350 ms de acomodacao
e ACK_SIDE_KEYUP. Nenhuma mudanca nas teclas, captura, compressao ou
pausas. O log XP_TIMING e emitido apos ACK e liberacao do lock.

Campos: lock_wait_ms, keydown_keyup_ms (inclui chamada da funcao),
settle_ms, ack_send_ms e command_to_ack_ms. last_capture registra
ultimo envio concluido, com gatilho, conexao, GDI/BitBlt, escrita BMP,
limpeza/leitura, zlib, envio e duracao sob lock. O campo
last_capture_end_relative_to_command_ms distingue ultimo envio anterior
(negativo) de envio concluido apos inicio da solicitacao (positivo).
Nao atribuir toda a duracao de last_capture ao comando SIDE; o lock pode
ter sido adquirido sem espera, ou estar ocupado por check_trigger sem
captura. A duracao command_to_ack comeca depois do recv do comando, nao
no socket do ODIN; nao sincroniza relogios nem confirma luz fisica.

Ativar no CMD do XP, apos backup e copia manual da referencia:

```cmd
set VISIONX_XP_TIMING=1
python agente_industrial_xp.py
```

Teste supervisionado/isolado: coletar 20 linhas XP_TIMING (ha DOWN
pos-julgamento e reafirmacao por evento), juntamente com 10 relatorios
do ODIN. Nao confundir numero SIDE com numero de ciclo ODIN. Nao
reduzir a acomodacao antes da medicao e validacao visual TOP/SIDE.
Para desativar, encerrar agente, executar `set VISIONX_XP_TIMING=` e
reiniciar. A referencia no GitHub nao altera o XP operacional.

Teste sem AOI, no computador moderno, raiz de visionx-neural:

```powershell
python -m unittest discover -s tests -p test_xp_side_timing.py
```

Validacao real pendente. O diagnostico e opcional, nao grava novos
arquivos, nao muda modelos nem julgamentos; o custo do log pode
influenciar proximos comandos e deve ser considerado na comparacao.


## 26/11/2026 — Validacao de relogio e benchmark ZLIB offline

Registros fotograficos XP_TIMING apresentaram settle medido por
perf_counter inferior aos 350 ms configurados. Nao se conclui que o
sleep real foi curto: relogio de alta resolucao legado ou copia local
podem divergir. O agente v2 acrescenta GetTickCount (DWORD com rollover)
para SIDE e compressao; timer grosseiro, zero tick nao significa
operacao instantanea. Nao altera nenhum sleep.

`xp_benchmark_zlib.py` usa biblioteca padrao Python 3.4. Executar no XP
com agente parado e processo fisico isolado, usando ultimo
TEMP/aoi_trigger.bmp (ou caminhos BMP reais explicitamente indicados).
Nao captura tela, abre socket ou envia teclas. Verifica sleep 50/350/1000
ms com ambos os relogios; compara niveis 1/3/6, alternando ordem, 12
repeticoes por imagem, e exige igualdade integral dos bytes BMP apos
cada descompressao. Registra tamanho, limite receptor 16 MiB, medias,
mediana e amostras. Decode medido no XP nao representa decode ODIN.

```cmd
python xp_benchmark_zlib.py --offline > benchmark_zlib.json
```

Enviar JSON para analise. Nao escolher nivel automaticamente.
Depois de validar relogio, igualdade, tamanho e ganho, o agente pode
ser testado manualmente com VISIONX_XP_ZLIB_LEVEL=1 ou 3; ausente ou
invalido usa 6 (padrao zlib anterior). Configuracao local ao XP;
protocolo BMP/zlib e protecoes SIDE permanecem. Requer substituir
manualmente agente e copiar script de benchmark; guardar backup.
Nao transferir configuracao de rede diferente da maquina operacional.
Testes locais (sem Win32 GUI):

```powershell
python -m unittest discover -s tests -p test_xp_benchmark_zlib.py
python -m unittest discover -s tests -p test_xp_side_timing.py
```

Validacao real pendente; nao ha ganho medido no XP para niveis 1/3.


## 26/11/2026 — Benchmark limitado com AOI em operacao

Operador informou que nao pode parar a AOI. Nenhuma mudanca adicional
no agente. O script exige escolha explicita --offline (AOI isolada) ou
--live (somente com permissao e supervisao local). Live verifica
SetPriorityClass/GetPriorityClass IDLE_PRIORITY_CLASS no proprio processo
antes de qualquer medicao; aborta se falhar. Nao muda prioridade da AOI
ou agente, nao usa rede, nao envia teclas nem modifica arquivo original.
Faz duas leituras limitadas do BMP, com intervalo 250 ms, verifica
metadados, tamanho declarado, assinatura, offset e igualdade integral;
maximo 3 tentativas com pausas de 3 s. Retem snapshot imutavel em RAM,
limite 8 MiB; preferir caminho de BMP estatico existente se disponivel.
Essa verificacao nao garante atomicidade em todos os cenarios; uma
leitura compartilhada breve pode conflitar com gravacao exclusiva.

Live limita a um BMP e 3 repeticoes de cada nivel (9 compressoes e
9 descompressoes), sem aquecimento, alterna ordem e dorme 3 s entre
amostras. Mede somente a operacao, nao o descanso. JSON v2 inclui modo,
prioridade, hash do BMP e amostras. Nao interpretar medidas com IDLE
como capacidade exclusiva da CPU: escalonamento AOI pode aumentar os
tempos. Prioridade IDLE nao limita I/O, RAM, largura de banda nem garante
impacto zero. Se nao houver autorizacao local ou nao puder supervisionar,
nao executar na AOI; usar BMP estatico no PC moderno para avaliar tamanhos
e roundtrip, sem extrapolar latencia XP. Se houver qualquer lentidao,
interromper imediatamente via Ctrl+C; relatorio parcial nao e valido.

Copiar somente novo xp_benchmark_zlib.py para XP, abrir CMD separado
(nao encerrar agente). Com autorizacao local e supervisao:

```cmd
python xp_benchmark_zlib.py --live > benchmark_zlib.json
```

Nao executar o comando antigo sem --live/--offline. Manter nivel 6 e
SIDE atuais. Testes automatizados locais pendentes e validacao real
pendente. Nenhum ganho de compressao na linha foi comprovado.


## 26/11/2026 — Etapa 4.3: BMP RAM (candidato, nao homologado)

Agente e modulo xp_capture_bmp.py devem ficar juntos; Python 3.4,
Win32 GDI e biblioteca padrao, sem nova dependencia pip. Por padrao
disk, mesmo BMP em arquivo temporario e ZLIB. O modo audit usa um unico
BitBlt, grava BMP legado e extrai DIB de 32 bits bottom-up BI_RGB via
GetDIBits, com HBITMAP deselecionado e selecao restaurada. Compara
dimensoes, formato, comprimento e todos os bytes BGRX, inclusive byte
reservado, conservadoramente; ignora somente campos de cabecalho sem
efeito nos pixels. Nao compara capturas em instantes diferentes.
Dez amostras separadas por >=5 s, sempre envia legado; falha trava
fallback para sessao, sem tentar converter formatos desconhecidos.
Falha na restauracao da selecao descarta frame atual (sem reutilizar
captura anterior), e futuras capturas usam disco.

A auditoria gera xp_bmp_audit.json na pasta do agente ao terminar ou
falhar; gravacao fora do lock e apos envio, relatorio anterior removido
no startup opt-in. GetTickCount tem resolucao limitada, tempos disk
incluem escrita/leitura, RAM inclui extracao/construcao; nao sao
medidas do ciclo integral. Validar primeiro modo audit, nao modo ram.
Como AOI nao pode ser parada, aguardar oportunidade autorizada de
reiniciar agente e supervisao local. Nao garantir impacto zero:
auditoria adiciona uma extracao/compare em dez capturas, com
espacamento, e pode elevar tempo. Se houver interferencia, retornar
ao modo disk no proximo reinicio autorizado; nao alterar a linha
fisica nem iniciar segunda instancia do agente.

```cmd
set VISIONX_XP_BMP_MODE=audit
python agente_industrial_xp.py
```

Preservar VISIONX_XP_ZLIB_LEVEL=3 se ativo na maquina, IP e configuracoes
locais. Enviar xp_bmp_audit.json e historico Copiar ciclo XP. Nao
precisa enviar XP_TIMING do terminal. Modo ram implementado mas
nao autorizado nesta etapa: requer opt-in explicito e repete 10
comparacoes com sucesso a cada startup antes de enviar RAM; sem
paridade nunca promove. Em falha retorna disco; fallback tambem quando
modulo ausente. Se RAM ativo, a ultima copia BMP temporaria em disco
fica antiga; nao usar para medir captura atual. Nenhuma alteracao em
portas, protocolo ZLIB, tecla, sleeps, lock ou redes neurais.

```powershell
python -m unittest discover -s tests -p test_xp_capture_bmp.py
python -m unittest discover -s tests -p test_xp_side_timing.py
python -m unittest discover -s tests -p test_xp_benchmark_zlib.py
```

Testes automatizados e validacao Win32 real pendentes. Sem resultado
fisico nao afirmar ganho nem promover. Atualizacao GitHub nao instala
agente no XP; backup e copia manual obrigatorios.


## 27/11/2026 — Correcao candidata da selecao GDI na auditoria RAM

O xp_bmp_audit.json v1 retornou 1/10 pares identicos (3914454 bytes,
32 ms disco, 0 ms tick RAM) e failure "Bitmap GDI nao selecionado
como esperado.". Nao identifica qual condicao inicial falhou. Duas
hipoteses tratadas, nao comprovadas no XP: representacao assinada
PyWin32 versus unsigned ctypes e SaveBitmapFile deixando original
selecionado. Normalizar por largura real do ponteiro, rejeitar NULL,
HGDI_ERROR e selecao inesperada; aceitar somente bitmap capturado
ou original conhecido. GetDIBits sempre com captura deselecionada
e restaurar estado de entrada, abortando frame se restauracao falhar.
Nenhuma relaxacao na igualdade BGRX, dimensoes, formato ou 10 pares.
Relatorio v2 acrescenta last_gdi e gdi por amostra (handles, etapa,
estado apos selecao/restauracao, linhas retornadas). Nao prova
causa original ou iluminacao fisica. Sem novos arquivos de imagem.

Somente xp_capture_bmp.py alterado em runtime. Manter o agente do
commit cf970484c1f318fc2f440db75177ee9c8fbdd97e e ZLIB 3.
Em reinicio autorizado, copiar novo modulo, modo audit, enviar
xp_bmp_audit.json v2. Nao ativar ram. Se nao houver janela de
reinicio, manter versao operacional. Testes simulados podem verificar
a maquina de estados e handles, nao substituem Win32 real.


## 27/11/2026 — Etapa 4.7: pacing adicional apos envio rapido (experimental)

O loop original espera 180 ms apos envio com lease (3 s sem lease),
mais 100 ms no fim de cada iteracao. Testar isoladamente a segunda
pausa: 50 ms somente apos envio bem-sucedido e lease ainda ativo.
Padrao/valor invalido 100 ms; 180 ms incluindo wakeup ON, 3 s,
polling ocioso, espera de erro, 25 s de lease e SIDE 350 ms intactos.
Nenhum ajuste em captura, ZLIB, GDI, protocolo, 0/1 ou ACK.
A soma nominal das pausas passa de 280 a 230 ms, nao e intervalo
real entre frames: captura, rede, lock e escalonamento somam tempo.
Aumento de carga possivel; nao afirmar melhora de ciclo ou impacto zero.
Erro no caminho captura/rede enquanto lease ativo desabilita teste
na sessao; falha do relatorio tambem desabilita. Lease ausente/expirado
usa sempre espera adicional de 100 ms.

Copiar somente agente_industrial_xp.py (guardar IP/configuracoes
locais e backup), manter xp_capture_bmp.py atual. Sem reiniciar AOI
ou segunda instancia; somente em janela autorizada para reiniciar
agente com supervisao. Manter ZLIB 3, BMP ram e ODIN com 350 ms.
No CMD que inicia agente:

```cmd
set VISIONX_XP_FAST_LOOP_MS=50
python agente_industrial_xp.py
```

Nao tornar novo parametro permanente antes da validacao. Relatorio
xp_capture_pacing.json e gravado no startup, apos 20 amostras ou falha,
fora do lock. Campos: configuracao, effective_fast_loop_ms (quando
lease ativo e envio bem-sucedido), post_send_wait_tick_ms e
loop_wait_tick_ms (GetTickCount, resolucao limitada). Nao mede CPU,
frequencia real, identidade fisica nem latencia integral.
Coletar o JSON com sample_count=20 e os dez ultimos ciclos ODIN;
comparar com etapa 4.6, conferir comportamento local da AOI, CPU/rede
se disponivel e ausencia de travamentos. Se houver interferencia,
retornar a 100 ms no proximo reinicio autorizado:
set VISIONX_XP_FAST_LOOP_MS=100. Sem acesso a instalacao fisica,
testes e ganho real pendentes. Nao reduzir 180 ms nesta etapa.

```powershell
python -m unittest discover -s tests -p test_xp_fast_loop_trial.py
python -m unittest discover -s tests -p test_xp_side_timing.py
python -m unittest discover -s tests -p test_xp_capture_bmp.py
```


## 27/11/2026 — Etapa 4.8: sincronizacao experimental apos ACK SIDE

Etapa 4.7 nao aprovada: 20/20 amostras confirmaram pausa adicional
62–63 ms com configuracao 50; 3/10 ciclos ODIN tiveram 2 frames
antecipados e ACK ate frame valido 688–720 ms. Nove transicoes
completas por lote, eventos distintos e sem medida CPU. Hipotese:
cadencia cruza o cutoff do receptor, nao causa comprovada. Retornar
FAST_LOOP_MS=100, manter 180 ms, ZLIB 3, BMP ram e paralelizacao.

Teste opt-in local VISIONX_XP_SIDE_PHASE=1: apos cada ACK SIDE
sincronizado com lease rapido, registrar GetTickCount depois de
sendall dentro do lock. Antes de consultar gatilho/capturar, respeitar
375 ms desde esse marco. Esperar somente o restante fora do lock;
rever ACK mais novo e lease sob lock. 25 ms de margem sobre cutoff
350 ms ODIN para granularidade/rede; nao prova instante do ACK
no receptor. Nao reduzir acomodacao de 350 ms em nenhum lado,
primeiro descarte/reafirmacao, exclusao do ultimo frame ou votos.
Nao alterar 180/100 ms, protocolo, teclas, timeout ou compressao.
Nao combina com FAST_LOOP_MS=50; padrao desativado.
Aplica-se a todo PRESS_DOWN_SYNC sob lease rapido, inclusive
preflight, nao distingue peca nem fase; pode atrasar aquisicao.
Erro de captura/rede ou relatorio desativa experimento na sessao.
Lease inativo cancela gate; sem ACK novo nao reter captura indefinidamente.

Copiar somente agente_industrial_xp.py, preservar IP e backup, manter
modulo BMP. Reiniciar agente somente em oportunidade autorizada;
nao parar AOI, nao executar segunda instancia. CMD:

```cmd
set VISIONX_XP_FAST_LOOP_MS=100
set VISIONX_XP_SIDE_PHASE=1
python agente_industrial_xp.py
```

Relatorio xp_side_phase.json no startup e apos 20 primeiros envios
bem-sucedidos apos ACK (ate 10 s), ou falha. requested_extra_wait_ms
e soma de esperas solicitadas, nao medida real; ack_to_capture_start
usa GetTickCount e inicio antes de conectar TCP. Nao e medicao
ODIN; nenhum ID correlaciona amostra a ciclo. Capturas sem lease
ou ACK substituido nao entram. O ODIN pode nao receber frame
antecipado para comparacao: isso nao comprova igualdade nem luz.
Enviar JSON com sample_count=20 e 10 ciclos consecutivos ODIN.
Avaliar early_frames, ACK ate imagem valida, transicoes completas e
comportamento local da AOI; sem promessa de ganho. Se houver regressao,
voltar VISIONX_XP_SIDE_PHASE=0 no proximo reinicio autorizado.
Nao tornar permanente antes de validar. Testes locais e operacao pendentes.

```powershell
python -m unittest discover -s tests -p test_xp_side_phase.py
python -m unittest discover -s tests -p test_xp_side_timing.py
python -m unittest discover -s tests -p test_xp_fast_loop_trial.py
```
