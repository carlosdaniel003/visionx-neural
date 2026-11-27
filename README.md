## 27/11/2026 — Etapa 4.8: sincronizacao experimental apos ACK SIDE

Pausa adicional 50 ms nao aprovada: em 3/10 ciclos houve dois frames
antecipados e espera apos ACK ~688–720 ms. Manter FAST_LOOP_MS=100.
Opt-in separado VISIONX_XP_SIDE_PHASE=1: gate local de 375 ms apos
sendall ACK_SIDE_KEYUP com lease rapido. Espera fora do lock,
reavaliacao a cada ACK, sem alterar o protocolo nem a janela ODIN.
Relatorio xp_side_phase.json (20 primeiros envios apos ACK).
Padrao desligado, teste supervisionado, instalacao manual do agente.
Nao promete reduzir latencia; objetivo reduzir trafego antecipado.

---

## 27/11/2026 — Etapa 4.7: teste de pausa adicional XP

`VISIONX_XP_FAST_LOOP_MS=50` e opt-in local: reduz somente a espera
adicional apos envio bem-sucedido com lease rapido de 100 para 50 ms.
Mantem 180 ms pos-envio, polling ocioso, erro, modo normal 3 s,
lease e SIDE 350 ms. Erro de captura/rede durante lease trava retorno
a 100 ms na sessao. Relatorio xp_capture_pacing.json com 20 amostras
GetTickCount, sem XP_TIMING. Padrao 100 ms. Instalar agente manualmente
apenas em reinicio autorizado; validar carga e ciclos antes de promover.
[Procedimento](docs/AGENTE_INDUSTRIAL_WINDOWS_XP.md).

---

## 27/11/2026 — Auditoria BMP RAM: compatibilidade dos handles GDI

Auditoria XP obteve 1 par BGRX identico, mas falhou na selecao seguinte.
Normalizacao de handles assinados/sem sinal pela largura do ponteiro,
tratamento do bitmap ja deselecionado e diagnostico v2 por amostra.
Nenhuma promocao a RAM: modo audit continua enviando disco, exige 10
pares. Trocar somente xp_capture_bmp.py no XP em reinicio autorizado.
Validacao Win32 real pendente.

---

## 26/11/2026 — BMP em RAM experimental no agente XP

Modo padrao DISCO. `VISIONX_XP_BMP_MODE=audit` compara dez pares
do mesmo BitBlt (intervalo minimo 5 s), sempre envia BMP legado e
gera xp_bmp_audit.json. Modo ram somente opt-in futuro, exige nova
auditoria integral da sessao; fallback em falha. Preserva ZLIB, 0/1,
SIDE, protocolo. Copiar agente e modulo xp_capture_bmp.py manualmente,
somente em reinicio autorizado. Validacao Win32 real pendente.
[Procedimento](docs/AGENTE_INDUSTRIAL_WINDOWS_XP.md).

---

## 26/11/2026 — Benchmark ZLIB e relogio legado

Script independente `xp_benchmark_zlib.py` compara niveis 1/3/6 no BMP
real, com verificacao integral sem perdas e GetTickCount versus
perf_counter. Escolha explicita --offline ou --live. Live exige IDLE
confirmado, um snapshot BMP em RAM, 3 repeticoes por nivel, sem
aquecimento e 3 s de descanso por amostra; nao garante impacto zero. Agente preserva nivel 6 por padrao, permite opt-in
supervisionado por VISIONX_XP_ZLIB_LEVEL e registra segundo relogio em
XP_TIMING v2. Nenhuma espera SIDE foi reduzida. Procedimento em
[documentacao do agente](docs/AGENTE_INDUSTRIAL_WINDOWS_XP.md).

---

## 26/11/2026 — Diagnostico opcional de latencia SIDE no agente XP

Referencia para ODIN/test_rede_neural: `VISIONX_XP_TIMING=1` habilita
linhas XP_TIMING com espera pelo lock de captura, tecla DOWN, acomodacao,
ACK e duracoes do ultimo envio de imagem. Mantem 350 ms no agente,
protocolo e pausas existentes. Nao altera os modelos ou o ODIN central.
Instalacao manual no XP obrigatoria; procedimento e limites em
[docs/AGENTE_INDUSTRIAL_WINDOWS_XP.md](docs/AGENTE_INDUSTRIAL_WINDOWS_XP.md).
Validacao fisica pendente.

---

## 11/11/2026 — identidade do frame completo no início da SIDE

O inventário SHA já aquecido da KNN C agora permite consultar em O(1) se
a **tela inteira XP** corresponde a um PNG do acervo OK/NG na mesma luz.
O arquivo correspondente é revalidado por SHA antes do resultado, e
novamente no gate de Produção. Não é igual ao par AOI exato (recortes
gabarito/teste) nem converte similaridade KNN em identidade.

Quando a CNN V3 época 5 concorda com a identidade exata e as referências
top-1 da KNN A/B apontam para o mesmo PNG/SHA, a SIDE pode terminar
sem TOP/MID, inclusive quando os votos ponderados KNN divergem.
Para OK a sonda física de ausência precisa retornar NO_STRONG_EVIDENCE,
e conflitos humanos ou entre pastas bloqueiam a antecipação.
Não há exceções por evento/categoria/arquivo nem alteração de pesos.
O indicador visual mostra FRAME EXATO já na SIDE em vez de PENDING;
julgamento automático continua não confirmado para treinamento.
O caso real de 10/11 exige replay com o PNG XP original para determinar
se a captura foi realmente pixel-idêntica.

---

## 09/11/2026 — Produção: decisão automática após V3 all-clear nas três luzes

O evento FALTANDO `ac3fa0e828d1489eb21e325b948d88c8` teve
SIDE/TOP/MID OK, score físico zero, V3 época 5 íntegra e votos
KNN A/B OK nas três luzes, mas a UI exigia tecla 0/1 por causa
de `cnn_v3_primary_ok_requires_independent_confirmation`.

O novo contrato `production_supervised_v3_multilight_all_clear_ok_v1`
revalida a captura completa `multilight_all_clear`, votos/checkpoint
V3 época 5 de todas as luzes, score direcional <1% NG em cada,
evidência física zero, ausência de NG/revisão/conflito, coerência
do score final e KNN A/B apontando a mesma referência OK por luz.
Em Modo Produção binário armado, espera o segundo de apresentação
e envia 0/OK automaticamente, sem solicitar 0/1 por peça nesta rota.
Espaço, geração/peça, ACK e prevenção de duplicação permanecem.
Não libera toda V3 isolada: rotas sem provas ainda podem bloquear
a saída; resultados automáticos continuam não verificados para treino.

---

## 06/11/2026 — KNN C: recuperar pequenos deslocamentos nos mapas e explicar o score

No evento DESLOCADO `c36a7a0f46644bdd98af691f2a9b6d41`, a
SIDE encontrou os mesmos candidatos OK no topo A/B do acervo,
mas reportou similaridades 82,96% / 80,11%, enquanto a CNN V3
classificou NG 99,21%. Esses números são **pontuações de mapas de
diferença gabarito/teste**, não porcentagem de pixels idênticos.

O comparador da KNN C agora testa translação pequena (até uma
célula de seu mapa 16×16) para evitar perda por desregistro. A
recuperação por ROI é limitada a **até +0,04** na pontuação;
ausência de ROI, mapas de baixa informação e anomalias diferentes
não ganham pontos. A/B ainda empregam os mesmos mapas e pesos, sem
alterar cache, rótulos, CNN, memória humana ou comando XP.

Cada `knn_c.neighbors_A/B[].focus_comparison` expõe
`baseline_similarity`, `translation_gain`, `original_groups`,
`registered_groups` e `translation_cells` para localizar a
perda real. Os testes verificam correspondência deslocada e
rejeição de contraprovas. Não interpretar score próximo de 1
como identidade humana confirmada nem promover automaticamente
um NG a OK sem evidência validada.

---

## 06/11/2026 — SIDE OK forte mesmo com KNN A parcialmente divergente

Evento EMBORCADO observado: CNN V3 época 5 reportou OK quase absoluto
na SIDE; KNN A/B tinham a mesma fonte OK no topo (>99% em ambos),
mas A retornou REVISAO por um NG distante na quinta posição.
A memória humana OPERATOR_CONFIRMED favoreceu OK (99,886927%)
sobre NG (96,468608%), mas ficou AMBIGUOUS pelo limiar geral de 4pp.

O novo contrato SIDE específico aceita conclusão visual OK sem TOP/MID
quando, cumulativamente, o score V3 ≥99,5%, ambas fontes KNN top-1
são OK, têm SHA idêntico e similaridade ≥99%, A traz apenas um NG
na cauda com margem ≥4pp, B tem cinco OK, e a memória humana
verificável tem OK ≥99,5% e vantagem ≥3pp. Mantém todos os
gates de checkpoint, luz, captura, conflito e veto físico. Não muda
os limiares gerais da KNN nem a memória humana. A política de
Produção supervisionada revalida o contrato antes do comando 0/OK;
Teste/Sombra só encerram a análise visual. Há regressões positivas
e negativas sem tratamento por nome de arquivo.

---

## 06/11/2026 — SIDE V3 época 5 no Modo Produção supervisionado: 0/1 automático

Quando a V3 termina a SIDE com o contrato de corroboração verificado
`side_v3_epoch5_corroborated_test_review_v1`, a Produção armada
pelo controlador envia automaticamente `0/OK` para `FALHA FALSA`
ou `1/NG` para `DEFEITO REAL` após apresentar o veredito por
1.000 ms. A evidência é revalidada antes da emissão; Espaço, mudança
de evento, erro de captura, SHA inválido e falha de ACK mantêm as
proteções existentes. Modo Teste e Sombra não enviam XP.

O contrato exige CNN V3 época 5 com voto íntegro e corroboração
KNN C/memória; não autoriza liberação a partir de qualquer score
V3 isolado. Sem homologação física cega, julgamentos automáticos
permanecem não verificados para treinamento.

[Contrato de Produção](docs/ODIN_PRODUCTION_CONTINUOUS_AUTO_20261028.md).

---

## 06/11/2026 — SIDE NG com consenso de vizinhos, mesmo sem match humano

Quando a CNN V3 época 5 verifica NG >=97%, a KNN C vota NG em A/B,
os dez vizinhos NG têm proveniência e acordo de referências, e a memória
consultada não contradiz, a SIDE pode encerrar o diagnóstico visual sem
TOP/MID, embora a KNN continue em REVISAO por distância insuficiente.
Sem promover rótulos históricos a prova física ou autorizar `1/NG` no XP.
[Contrato](docs/ODIN_AOI_UNIVERSAL_SIDE_V3_20261105.md).

---

## 06/11/2026 — SIDE NG corroborada por memória humana e acervo

A CNN V3 época 5 pode encerrar visualmente uma SIDE NG >=97% mesmo
com KNN C diagnóstica REVISAO, quando a memória humana NG confirmada,
o acervo verificado reconciliado e os vizinhos A/B NG concordam.
Sem TOP/MID para essa rota visual, sem autorização automática de
1/NG ao XP. [Contrato e regressões](docs/ODIN_AOI_UNIVERSAL_SIDE_V3_20261105.md).

---

## 05/11/2026 — SIDE antecipada com V3 época 5 no Modo Teste

A primeira iluminação pode finalizar **somente o diagnóstico visual de Teste**
quando a V3 época 5 verificada tem score direcional >=97% e KNN C A/B
concordam seletivamente, incluindo cinco vizinhos da mesma classe em cada
descritor. O resultado permanece **supervisionado** e não autoriza 0/1 no XP.
Em Produção/Sombra, a V3 experimental sem prova operacional independente
continua para TOP/MID; rotas anteriores de memória/NG permanecem intactas.

[Contrato, testes e limites](docs/ODIN_V3_SIDE_ANTECIPADA_TESTE_20261105.md).

---

## 05/11/2026 — Repetir auditoria integral com V3 época 5 e índice XP

O replay offline usa todos os PNGs originais de `ok_archive` e
`ng_archive`, SEM MSS, com a nova opção que exige o SHA e a época 5
e confere o índice SHA real usado pelo XP:

```powershell
python -X utf8 -m src.scripts.audit_v3_full_archive --root . --require-epoch5 --verify-runtime-archive
```

O relatório separa **CNN OK/NG**, identidade de frame exata no acervo
(incluindo conflitos de pasta) e semelhança com **outra imagem**
(leave-one-out). Diagnóstico exclusivamente offline: sem modificar
pesos, memória, rótulos, Produção ou enviar 0/1. A execução real
dos PNGs/checkpoint depende da estação do operador.

[Procedimento e interpretação](docs/ODIN_V3_EPOCA5_REPLAY_INTEGRAL_ACERVO_20261105.md).

---

## 05/11/2026 — CNN V3 época 5: substituição operacional por autorização explícita

O operador escolheu a **época 5** para substituir a época 3 em Teste,
Sombra, MSS e Produção do VisionX AOI, apesar de **2 OK→NG em
219 exemplos de validação**. A V3 5 acertou **24/24 pares NG
revisados no TREINO** e 14/14 revisões antigas, mas não passou
num teste cego independente. Isso não é homologação de precisão.

A implantação usa um ponteiro local reversível, relatório e snapshot
verificados por SHA; a época 3 permanece disponível para rollback.
O código não retorna à V2 nem libera 0/OK somente pelo score V3.
O arquivo `.pt` da época 5 está na estação e NÃO no GitHub:
**após `git pull` é obrigatório executar**:

```powershell
python -X utf8 -m src.scripts.activate_aoi_quality_v3_epoch5 --root . --activate
```

[Procedimento, riscos, SHA e rollback](docs/ODIN_AOI_V3_EPOCA5_IMPLANTACAO_20261105.md).

---

## 05/11/2026 — 25 NG confirmados para novo fine-tuning V3 offline

Após auditar 1.111 PNGs, o operador confirmou **25 dos 26 NG→OK**
como NG físico; o caso restante foi apagado e excluído.
A nova revisão liga essas fontes por SHA e fornece treinamento experimental
a partir da V3 época 3 verificada, sem atualizar o checkpoint ativo.
Os 25 PNGs correspondem a 24 pares únicos; todos ficam em treino,
enquanto a seleção da época exige não regredir OK→NG nem NG→OK
na validação. Ver [procedimento offline](docs/AOI_V3_25_NG_CONFIRMADOS_FINE_TUNING_20261105.md).

---

## 05/11/2026 — Auditoria integral da V3 no acervo original, sem MSS

A ferramenta `python -X utf8 -m src.scripts.audit_v3_full_archive --root .`
percorre **todos os PNGs OK/NG**, executa o extrator AOI e o checkpoint V3
da estação uma única vez por fonte, separa falsos NG/OK por categoria
e iluminação e apresenta recuperação visual leave-one-out sem autoacerto.
Gera relatórios JSON/CSV/TXT em `reports/aoi_v3_full_archive_audit/`;
não altera o modelo, a memória nem o XP.
[Procedimento e limites](docs/AOI_V3_AUDITORIA_INTEGRAL_ACERVO_20261105.md).

---

## 05/11/2026 — CNN AOI V3 principal + reconhecimento de acervo no MSS

A V3 época 3 foi conectada como **classificador visual primário** nas categorias
FALTANDO, EMBORCADO, INVERTIDO e DESLOCADO, inclusive em Teste/MSS,
Sombra e Produção. A V2 **não executa mais inferência** nessas rotas
do aplicativo; os arquivos e relatórios V2 continuam disponíveis apenas
para auditoria histórica. MUITO ADESIVO mantém seu especialista próprio.

O MSS usa agora o mesmo scanner visual do XP para localizar frames
idênticos/semelhantes em `ok_archive` e `ng_archive`, nas três
iluminações, com identificação separada de **frame completo exato**
e **par gabarito/teste exato**. Labels da pasta são provisórios:
o scanner não reclassifica automaticamente uma peça nem envia 0/1.
Os relatórios e painéis identificam a CNN V3 efetivamente usada.

**Segurança:** o checkpoint V3 ainda não passou em holdout físico independente
e já classificou NG reais como OK. Por isso, **OK da V3 não autoriza
automaticamente 0/OK no XP**, embora seja exibido como classe visual.
A memória humana verificada mantém prioridade. Retreinamento online V2
foi desligado para a operação V3; aprendizagem KNN humana permanece.

[Integração, limitações e teste local](docs/ODIN_V3_PRIMARIA_MSS_PARIDADE_20261105.md).

---

## 04/11/2026 — Integração controlada V3 época 3 na estação (veto NG)

O operador autorizou incorporar a CNN V3 da época 3 ao fluxo
real. O checkpoint experimental classificou corretamente **13/14**
correções humanas dentro do treino; ainda **liberou 1 NG real**
nesses 14 e **3 NG provisórios** na validação, sem teste independente
da época 3. Portanto a integração **não substitui inteiramente a CNN V2**
nem concede PRESS_0/OK só com o voto V3.

A V3 atua sobre pares gabarito/teste **sem depender da categoria AOI**:
um NG V3 comprovadamente carregado por SHA pode vetar o OK legado
e resultar em rejeição `1/NG` pelo gate binário de Produção; um OK
V3 continua dependendo de confirmação pelas políticas existentes.
Memória humana exata mantém prioridade, a apresentação acompanha a
política XP, falha de checkpoint/luz interrompe o envio. O modo
permanece **desligado por padrão** e exige ativação explícita NA
ESTAÇÃO, que possui o arquivo `.pt`. Reversão via ponteiro local
separado, sem mudar o checkpoint ou `live_active.json` da V2.

[Procedimento e limites da implantação V3](docs/AOI_V3_PRODUCTION_NG_VETO_TRIAL_20261104.md).

---

## 04/11/2026 — CNN V3: auditoria de aprendizagem por época

O modelo selecionado na rodada de 18:38 permaneceu na época 0
e reproduziu 0/14 acertos nas correções humanas. O novo treinador
mede essas 14 imagens em **todas** as épocas, preserva snapshots
diagnósticos de cada época com SHA e indica por que foi rejeitada.
A seleção do candidato seguro continua baseada só na validação,
não no treino humano nem no teste. Não modifica a Produção/XP.

Detalhes: [CNN V3: aprendizagem por época](docs/AOI_V3_TREINO_SOMENTE_IMAGENS_REVISAO_15_20261104.md).

---

## 04/11/2026 — CNN V3 sem categoria AOI: 14 rótulos físicos conferidos

**Decisão:** a categoria retornada pela AOI não é verdade física nem
entrada de decisão da V3. A CNN continua vendo os pixels dos pares
gabarito/teste e a luz real. Treinamento, amostragem por classe,
split, seleção de época e métricas usam somente OK/NG.

As 15 imagens revisadas pelo operador foram vinculadas ao manifesto
por SHA-256: **9 NG confirmados (6 adesivos nos terminais e
3 componentes virados)**, **5 OK confirmados** e **1 incerto ignorado**,
inclusive quando seu PNG já foi excluído. Os 14 confirmados
entram no treino e os grupos semelhantes ficam longe do
teste/validação. O modelo anterior de 93% pode ser carregado
via relatório e hash verificados, sem alterar pesos produtivos.

A próxima rodada compara a V3 anterior com a V3 ajustada nas
novas partições e produz replay separado das 14 imagens
**dentro do treino**, sem confundi-lo com acerto em novas peças.

[Etapa CNN V3 somente por imagens e qualidade](docs/AOI_V3_TREINO_SOMENTE_IMAGENS_REVISAO_15_20261104.md).

---

## 04/11/2026 — Relato do operador e critérios permanentes do ODIN AOI

As dificuldades recorrentes relatadas durante meses de desenvolvimento
(alternância OK→NG/NG→OK, perda de decisões humanas após centenas de
eventos, superioridade prática observada da memória, acúmulo de regras
com regressões e valor das imagens históricas anteriores ao salvamento
automático) foram registradas como requisitos, sem declará-las resolvidas.

Documento de referência para próximas mudanças:
[Relato do operador e critérios de sucesso](docs/ODIN_AOI_RELATO_OPERADOR_E_CRITERIOS_DE_SUCESSO_20261104.md).

O documento também inclui o primeiro relatório real de treino V3
(200/215 no teste rotulado, com 10 NG→OK e 5 OK→NG, ainda não
aprovado para produção). A referência não autoriza promoção do modelo.

---

## 04/11/2026 — CNN V3: importar revisões humanas com acervo renovado

A nova preparação AOI da estação encontrou 1.112 capturas
(784 rotuladas NG, 328 rotuladas OK), 0 falhas de extração.
O primeiro treino V3 parou porque o documento de 9 decisões
humanas exigia o hash do manifesto de outubro completo.

A V3 passa a aceitar **somente em treino offline e com
autorização explícita** manifesto novo com todas as nove
fontes, verificando SHA-256 da captura original, do gabarito
e do teste de cada exemplo. Os demais treinadores continuam
exigindo o manifesto original; divergência em um par aborta.
Dados de arquivo são **rótulos provisórios**, não 1.112
verdades físicas independentes.

Com `git pull origin central`, repetir somente o comando
`train_aoi_quality_cnn_v3_offline` com o manifesto gerado
em 04/11; **não é necessário reextrair** o acervo novamente.
Comandos e detalhes em
`docs/AOI_QUALITY_CNN_V3_20261104.md`.

---

## 04/11/2026 — Motor CNN: candidato V3 comparativo AOI independente da memória

No evento `c93e28847255450bb552b0cc53373440` (EMBORCADO,
12:11, Teste), o operador mostrou o componente presente, mas
a CNN FALTANDO V2 pontuou NG em SIDE=0,999112, TOP=0,966406
e MID=0,997423, sem evidência física corroborada. A V2 aplica
pesos originalmente treinados com dados desbalanceados de
FALTANDO também nas demais categorias. Essa falha é de
**generalização do motor**, não de `par RGB exato`.

Foi criada `AOIQualityCNNV3` em
`src/core/neural/aoi_quality_cnn_v3.py`, uma arquitetura
**nova de comparação direta gabarito/teste**, com encoder
compartilhado e mapas espaciais de diferenças/correlação,
duas escalas e três iluminações. Um treinador offline
`src.scripts.train_aoi_quality_cnn_v3_offline` usa pares
reais extraídos das capturas AOI, augmentations fotométricas
**distintas** para gabarito/teste e regularização leve
de identidade (referência comparada a si mesma deve favorecer OK).
Não depende da memória/KNN na inferência.

O trainer usa separação protegida treino/validação/teste,
registra cobertura OK/NG por categoria/luz, contabiliza rótulos
humanos versus rótulos provisórios de pasta e compara o
candidato com a CNN V2 original verificada por SHA, preservando
a resolução nativa de cada checkpoint. Saída incompatível
com o carregador produtivo; `live_active.json`, pesos ativos,
memória, acervo e XP permanecem intactos. Nenhum ganho
industrial foi demonstrado sem rodar o treino e avaliar
eventos reais independentes.

Documentação/comandos:
`docs/AOI_QUALITY_CNN_V3_20261104.md`.
Testes:
`tests/test_aoi_quality_cnn_v3_offline.py`.
Workflow:
`AOI Quality CNN V3 Offline Tests`.

---

## 04/11/2026 — Caso INVERTIDO 11:43: CNN TOP alta, duas âncoras OK no acervo

Evento XP `a1e18960ebea42e4a180592137fea410` (11:43, Modo Teste).
O operador informou `FALHA FALSA`; o resultado anterior era
`REVISÃO OBRIGATÓRIA`, `multilight_local_review`.
A nova arbitragem `review_multilight_ok_consensus` registrava
`review_multilight_ok_attempt.reason=CNN_NOT_OK_LEANING_TOP`:
score NG experimental da CNN SIDE=0,146014, TOP=0,878903,
MID=0,106220. O limite anterior <=0,30 em cada iluminação
bloqueava o evento. Todos os scores são **não calibrados**.

A memória humana `OPERATOR_CONFIRMED` recuperou OK superior a NG
em SIDE=0,963603/0,952183, TOP=0,981184/0,945457,
MID=0,968618/0,939121. KNN visual da mesma categoria favoreceu
OK nas três luzes e não corroborou NG em nenhuma. A KNN C TOP
encontrou em primeiro lugar o **mesmo PNG OK** por A=0,840338
e B=0,884361; na MID, A=0,912498 e B=0,893909 recuperaram
o mesmo PNG OK da iluminação MID. Esses dois PNGs têm o mesmo
prefixo de evento arquivado, categoria e iluminações distintas.
Os vizinhos NG ficaram a pelo menos 0,075 abaixo em A e B.
Na SIDE, KNN C estava em `REVISAO` por desacordo:
A deu NG fraco 0,800839 e B recuperou OK 0,845481 com cinco
vizinhos OK; não é NG confirmado. `physical_score=0` não
é por si só prova de orientação correta.

**Alteração:** `src/core/review_multilight_ok_consensus.py`
adiciona modo `TOP_MID_ARCHIVE_OK_OVER_CNN_REVIEW`,
sem suprimir o modo conservador anterior (evento 10:30).
Exige checkpoint CNN verificado e igual entre luzes, TOP
inconclusiva <0,90, SIDE/MID <=0,20; três luzes com memória
humana OK acima de NG e índice visual sem NG corroborado;
duas âncoras de PNG OK TOP/MID com identidade de fonte A/B
e vantagem sobre vizinhos NG; divergência SIDE fraca com
B visualmente favorável a OK; fontes, hashes e categorias
coerentes; nenhum veto físico ou rótulo humano NG conclusivo.
Caso falhe, mantém revisão e registra motivo.

A classificação visual passa para `FALHA FALSA` **somente
para confirmação humana**. A política XP reavalia o contrato,
continua `auto_allowed=False`, `proposed_decision=""`:
nem `PRESS_0` aproximado nem fallback `PRESS_1` indevido.
A mudança não altera a CNN ativa, pesos, treinamento,
arquivos `ok_archive`/`ng_archive` nem o agente XP.

O ZIP/log fornecido contém **metadados e similaridades, não os
pares de pixels** necessários para treino supervisionado.
O GitHub não contém os PNGs locais nem o checkpoint ativo.
Não é justificável retreinar ou instalar pesos sem um
dataset rotulado por qualidade física e testes NG→OK em
capturas independentes. Regressão por valores reais do log:
`tests/test_review_multilight_top_mid_ok_recall.py`;
executada no workflow `General Multilight Tests`.

---

## 04/11/2026 — Evento INVERTIDO 10:30: revisão sem NG físico vira FALHA FALSA visual

**Evento real:** `5ba7734c810e44f8a3c2fa6b3f575293`, Modo Teste,
categoria AOI `INVERTIDO`, julgamento físico informado pelo operador: OK.
A fusão declarava `multilight_local_review`: SIDE NG CNN 0,13915791,
TOP 0,27591601, MID 0,00445298. Os três pedidos internos de revisão
bloqueavam a classificação, embora `physical_score=0` em todas as luzes,
sem NG KNN visual corroborado. Human recall favoreceu OK sobre NG em
SIDE (0,95869/0,93315), TOP (0,97218/0,94046), MID
(0,95244/0,92008), assim como o índice visual independente.
A KNN C SIDE recuperou a mesma fonte PNG OK nos descritores A/B;
TOP/MID C mostraram NG com similaridade fraca, não provas físicas.

A nova rota **`cnn_review_three_light_operator_ok_support_v1`**,
implementada em `src/core/review_multilight_ok_consensus.py` e
executada após corroboração KNN e a regra preexistente de memória,
exige: três CNN válidas do mesmo SHA, scores NG <=0,30 com ao menos
uma luz <=0,05; referências visuais OK de operador em três luzes,
maiores que NG com margens; índice visual completo e favorável a OK,
sem NG corroborado; KNN C SIDE com votos A/B OK e o mesmo PNG OK
em primeiro nos dois descritores, enquanto os NG TOP/MID não são
confiáveis; ausência de hard-NG e veto físico adverso.

**Escopo e segurança:** altera o veredito visual para `FALHA FALSA`
em Teste, Produção e Sombra quando o contrato é válido, sem
inventar par RGB exato, sem afirmar validação física de orientação,
sem treinar nem mudar pesos/checkpoints. **Não autoriza PRESS_0
automático**; o gate XP revalida as evidências antes da emissão.
No modo binário de Produção, um OK visual válido e sem permissão
automática abre a confirmação humana 0/1 da mesma peça em vez
de acusar falsamente "captura incompleta". Marcador adulterado,
veto físico ou captura incompleta causam bloqueio/parada segura.

Auditoria: `decision.review_multilight_ok_proof` e
`decision.review_multilight_ok_attempt`. Regressões com valores
do log, incluindo cenários adversos e estado de interface/XP:
`tests/test_review_multilight_ok_consensus.py`,
`tests/test_decision_verdict_feedback.py`,
`tests/test_production_continuous_auto.py`.
Testes sintéticos reproduzem números e proveniências do log; não
substituem validação física com as imagens e peças reais.

---

## 04/11/2026 — Interface: FALHA FALSA com confirmação XP pendente

No evento de Teste `3dcf76ffe38443aabc275b232cf70636`
às 10:11, o relatório final já apontava
`verdict=FALHA FALSA`, `is_defect=False` e
`fusion_rule=operator_visual_memory_multilight_ok_v1`, porém
`operator_review_required=True` fazia o overlay mostrar
`REVISÃO OBRIGATÓRIA`. A regra nova não estava entre as rotas
visuais OK reconhecidas por `verdict_feedback_state`.

`src/core/operator_visual_memory_consensus.py` agora exporta
`verified_operator_visual_memory_ok`, um contrato compartilhado:
três luzes, fonte humana confirmada, suporte/âncoras coerentes,
ausência de NG físico e sem identidade RGB exata. A UI usa essa
verificação para apresentar **FALHA FALSA** com tom OK; não trata
a pendência de confirmação como classe de defeito. A política
`production_decision_policy` reutiliza o mesmo contrato e
continua com `auto_allowed=False`, `proposed_decision=""`
nessa rota aproximada. O indicador
`operator_review_required` **continua verdadeiro** apenas
para distinguir ausência de permissão de comando XP.

Regressões de interface e política em
`tests/test_decision_verdict_feedback.py` e
`tests/test_operator_visual_memory_consensus.py`;
workflows `ODIN Unified Verdict and Memory Overlay` e
`General Multilight Tests`. Não foram alterados CNN, KNN,
memória persistida ou agentes XP.

---

## 04/11/2026 — Regressão real EMBORCADO 09:43: memória OK recuperada

O operador confirmou **FALHA FALSA** no evento
`ca2b12df6a9f47279e13e0a4856772c3`, Modo Teste. O veredito
anterior foi `DEFEITO REAL` pela fusão `multilight_strong_single`,
apesar de `physical_score=0`, KNN C SIDE `SUGERE_OK`,
memória humana OK SIDE=0,98948237 / TOP=0,98555393 e MID=0,95932525,
com NG humano inferior nas três luzes. A CNN trial classificou NG
0,99421895 na SIDE; TOP/MID ficaram em revisão.

**Causa:** a regra de memória adicionada anteriormente exigia
três NG fortes da CNN, memória MID OK >=0,965, todos os registros
originados da mesma luz e margens individuais >=0,07. A captura
rejeitava essas condições embora SIDE/TOP tenham
`aligned_archive=RECONCILED_OK` com registro humano
`OPERATOR_CONFIRMED` e PNG OK do mesmo índice.

**Correção:** `operator_visual_memory_consensus` conserva a rota
histórica de três luzes estritas e adiciona uma alternativa genérica:
duas iluminações com **fontes humanas OK e PNGs OK alinhados pelo
mesmo record_id**, similaridade e distância dos NG verificadas, mais
terceira luz favorecendo OK em memória humana + índice visual.
A fonte humana da terceira luz pode vir de outra iluminação da
mesma categoria; ela não conta como âncora. Uma CNN NG forte isolada
não anula essas contraprovas. Os vetos físicos locais e finais e
corroboração NG continuam prioritários.

A classificação exibida passa para `FALHA FALSA` **para confirmação
humana**. Não há correspondência RGB exata, nem autorização de
`0/OK` automático; o fallback de Produção também não pode
transformar esse caso em `1/NG` por falta de certeza.

Diagnóstico disponível: `decision.operator_visual_memory_consensus`
indica regra, âncoras e apoios; quando não aplicada após iniciar a
verificação, `decision.operator_visual_memory_attempt.reason` indica
qual gate bloqueou a classificação. A seção multilight do debug
também exibe esses dados.

Regressões: `tests/test_operator_visual_memory_consensus.py`, com os
valores reais do debug (sem os frames RGB) e controles negativos
sobre NG físico, terceiro apoio, alinhamento de arquivo e XP.
Não houve alteração dos pesos da CNN nem do protocolo XP.
O comportamento precisa de verificação física na estação isolada.

---

## 04/11/2026 — Prioridade da memória humana multilight sobre falso NG CNN

O módulo `src/core/operator_visual_memory_consensus.py` atua após a fusão
SIDE/TOP/MID e a análise KNN visual, independentemente do modo Teste,
Produção ou Sombra. Em categorias da CNN V2, uma CNN experimental com
consenso inválido não deve esconder três referências **humanas OK**
recuperadas pela memória persistente quando:
- as três memórias são da **categoria e iluminação atuais**, têm fonte
  `OPERATOR_CONFIRMED`, similaridade OK forte e margem sobre NG;
- o índice visual da mesma categoria favorece OK nas três luzes,
  sem NG corroborado, e a KNN C SIDE confirma sugestão de OK;
- não há suspeita registrada de ausência física nem rótulo exato conflitante.

Nessa situação a classificação visual passa de **DEFEITO REAL** a
**FALHA FALSA**, preservando o veredito CNN bruto e os IDs de proveniência.
A captura continua **aproximada, não par RGB exato**: em Produção a
`production_decision_policy` bloqueia o fallback automático
`production_binary_unverified_ng_v1`, exige confirmação antes de 0/1 e
não autoriza 0/OK simplesmente por similaridade. Exemplos com KNN
contraditório, luz faltando ou evidência física NG continuam no fluxo
original. Não modifica pesos CNN, não retreina o archive e não altera
o protocolo XP.

Reprodução de regressão:
`python -m unittest tests.test_operator_visual_memory_consensus -v`.
Os testes reconstituem scores de debug, mas não substituem inspeção física
de OK/NG inéditos nem homologação na estação.

---

## 04/11/2026 — Reanalisar XP cria novo julgamento e novo aprendizado

O botão **Reanalisar XP** está disponível em Teste e Produção.
A repetição da mesma anomalia visual só é autorizada após solicitação
explícita do operador (ou descarte válido sem 0/1); o receptor continua
exigindo novo frame transmitido, preflight SIDE, estabilidade, validação
AOI e novo event_id. Não recupera PNGs do disco nem a tela já avançada.

**Correção do contrato anterior:** uma reanálise intencional APÓS um
0/OK ou 1/NG transmitido NÃO é mais somente diagnóstico. Trata-se de
nova inspeção julgável. Em Produção o segundo ciclo apresenta o
veredito por 1 segundo e envia novamente 0/1, com geração própria,
controle de pausa, confirmação de transporte e contagem independente.
Em Teste, um novo clique humano 0/1 também envia outro comando XP;
falha na transmissão dessa reinspeção impede seu aprendizado.

A confirmação humana do novo evento alimenta imediatamente a memória
KNN persistente com proveniência e cronologia novas, e registra um JSON
de julgamento independente mesmo quando os pixels OK já existiam.
Imagens pesadas iguais continuam deduplicadas. Para categorias com
treinador CNN elegível, o caso humano reenviado é enfileirado para novo
treinamento online mesmo quando a rota de reconhecimento foi KNOWN_KNN;
promover um novo checkpoint continua condicionado às regressões.
A decisão humana mais recente prevalece em reconhecimentos posteriores
qualificados; decisões AUTO continuam em memória operacional separada
e **não viram supervisão humana**.

O botão não desativa globalmente a deduplicação, não libera callbacks
antigos para emitir 0/1 e não transforma uma imagem nova numa cópia
da anterior. A validação com saída física do XP isolada é obrigatória:
o segundo 0/1 pode avançar o estado da AOI novamente.

---

## 04/11/2026 — Produção: mostrar veredito por 1 segundo, sem rolagem

Após finalizar a análise (SIDE ou SIDE/TOP/MID), o ODIN já apresenta
`FALHA FALSA` ou `DEFEITO REAL` no aviso visual e inicia um único
temporizador Qt de **1.000 ms**. Concluído o segundo, executa o fluxo
automático **0/OK** ou **1/NG** já existente, após revalidar categoria,
captura, evento atual, autorizações físicas e sucesso do transporte XP.
Não existe mais a rolagem vertical/horizontal automática da interface,
nem o retorno ao topo para a apresentação dos especialistas. O conteúdo
continua disponível ao operador para inspeção manual.

`Espaço` pausa e congela o tempo restante; despausar retoma apenas
esse tempo. Correção manual `Espaço + 0/1` permanece possível **antes**
do comando automático ser transmitido, mas a janela passa a ser curta.
Trocar de modo, descartar ou perder o evento impede 0/1 atrasado.
Modo Teste/Sombra, capturas, modelos CNN/KNN, aprendizado, memória,
julgamento binário e agente XP **não foram alterados**.
Validação com o XP fisicamente isolado é obrigatória.
Contrato atualizado: `docs/ODIN_PRODUCTION_CONTINUOUS_AUTO_20261028.md`.

**Esta regra de 04/11 substitui a apresentação rolante descrita
nas notas históricas de 03/11 e anteriores abaixo.**

---

## 03/11/2026 — Memória automática em Produção e atalho pela SIDE

Uma decisão automática com comando 0/1 confirmado pelo XP passa a
registrar, em SQLite separado, a identidade visual **exata** do par AOI
da SIDE, mesmo se a análise original precisou de TOP/MID. Na recorrência
pixel-idêntica, o ODIN pode dispensar TOP/MID e aplicar uma decisão
binária após revalidação da política, da origem humana e da evidência
física. Uma SIDE atual NG jamais é convertida em OK por uma memória
AUTO. Contrato: `docs/ODIN_PRODUCTION_CONTINUOUS_AUTO_20261028.md`.

**Atenção:** histórico AUTO não equivale a confirmação humana, nem
retreina a CNN por conta própria. Testar com XP fisicamente isolado
antes de colocar o atalho em operação.

---

## 03/11/2026 — Produção: decisão 0/1 sem espera após rolagem

Depois de a interface percorrer a tela até o final (inclusive especialistas),
a decisão binária validada é encaminhada no próximo ciclo Qt: não há mais pausa
visual final nem a antiga janela adicional de 2/5 segundos. A rolagem, a
revalidação da política e a pausa por Space **durante a apresentação** continuam
ativas. Space não desfaz um comando 0/1 já transmitido. Testar com XP isolado
antes de usar a saída física. Contrato: `docs/ODIN_PRODUCTION_CONTINUOUS_AUTO_20261028.md`.

---

## 23/10/2026 — Recuperação supervisionada dos falsos NG CNN FALTANDO V2 (sem promoção)

O pré-carregamento KNN C está funcional na estação: `READY`, **1042/1042** PNGs, **276 OK / 766 NG**, **0 descartados**, cache 1042/1042, **18.484 segundos** no segundo preparo (7.044 ms inventário, 11.441 ms assinaturas). Isso corrige indisponibilidade, mas **não ajusta pesos CNN**.

### Resultados que justificam o experimento

O comparador offline `knn_cnn_shadow_20261023_123909_221885.json` contém 953 PNGs elegíveis CNN: **78 OK→NG**, **8 NG→OK**, dos quais os falsos NG FALTANDO são **13 SIDE, 15 TOP, 11 MID**. A KNN visual seletiva sugeriu OK para apenas **0/13 SIDE**, **5/15 TOP** e **0/11 MID**. Logo, liberar automaticamente qualquer voto KNN não resolveria esse padrão. Uma sugestão seletiva KNN também apresentou um NG→OK no replay de 1042 imagens; rótulos de pasta e eventos correlacionados não equivalem a avaliação independente.

### Preparar uma lista auditável de exemplos difíceis e NG de proteção

A auditoria agora considera **todas as categorias AOI efetivamente avaliadas pela CNN V2**, não apenas `FALTANDO`: a categoria AOI pode estar errada e serve exclusivamente para detalhar a origem de cada caso. Os exemplos fora do escopo da CNN não são contados como erros. As listas são **provisórias**, exigem revisão humana da qualidade real e do tipo físico antes de qualquer seleção para treinamento. Isso não amplia automaticamente o conjunto de treino específico FALTANDO nem autoriza a CNN a aprovar peças.

Com o ODIN fechado ou sem atividade industrial, e após usar **TREINAMENTO → VALIDAÇÃO DO ACERVO → Comparar KNN + CNN (experimental)**:

```powershell
python -m src.scripts.faltando_false_ng_recovery --report reports/startup_regression/knn_cnn_shadow_20261023_123909_221885.json --verify-files
```

O nome acima é o do relatório real compartilhado pelo operador; use o arquivo `knn_cnn_shadow_*.json` correspondente, se estiver em outra sessão. O comando exige mesmo inventário e **verifica SHA de cada PNG atual**. Se o acervo mudou, execute o comparador novamente antes da auditoria (não use relatório obsoleto). Saída `reports/startup_regression/faltando_hard_ok_recovery_*.json/.txt`, com ordem **SIDE primeiro**, scores CNN, vizinhos KNN, exemplos falsos NG SIDE de todas as categorias AOI analisadas pela CNN e exemplos NG semelhantes aos OK usados como **contraprovas**. Ele **não treina** nem corrige veredito.

### Gerar candidato CNN novo, só após revisão humana de pares AOI

Na interface de qualificação da CNN FALTANDO, revisar os exemplos difíceis e NG de proteção do relatório, confirmar **gabarito e captura**, rótulo real OK/NG e integridade de arquivos. É necessário um `manifest.json` de preparação e o `qualification.json` correspondente com revisão humana de cada par. Não utilizar a classificação automática ou simplesmente o nome da pasta como confirmação.

```powershell
python -m src.scripts.train_faltando_cnn_v2_verified_archive --manifest reports/faltando_neural/<pasta_preparacao>/manifest.json --hard-ok-recovery --epochs 5
```

O modo é **opt-in**, exclusivo do conjunto humano individualmente confirmado; recusa combinação com `--archive-labels-experimental`. Inclui reforço balanceado OK/NG em cada época, escolhe a época pelos conjuntos de desenvolvimento **sem consultar o holdout**, e executa um gate adicional: reduzir falsos NG de **SIDE** no holdout, não introduzir falsos NG no histórico e exigir **zero NG→OK observado em histórico/online/holdout**, inclusive não regressão NG por luz. O candidato permanece em `reports/faltando_neural/verified_candidates` com `hard_ok_recovery_acceptance` e **não é promovido**, mesmo se todos os gates passarem. Um holdout deste acervo não prova risco zero no próximo lote: requer eventos novos, revisão independente e autorização explícita antes de estudar qualquer ativação.

**Nenhuma mudança nos pesos ativos `c13ca329...`, roteamento, CNN de Produção, Strategy C, SIDE/TOP/MID, XP ou política 0/1.**

---

## 23/10/2026 — KNN C: inventário SHA otimizado e preparo antes do turno

- Evento real `d58b9595e8f446fc931a5bf041a0191f` (23/10 07:54): Produção julgou CNN FALTANDO V2 NG (score bruto `0.999850`) enquanto a KNN C permanecia `BUILD_SIGNATURES / 1 de 1042 PNGs`, com `elapsed_ms=303768`; decisão SIDE em `18.28s`, sem TOP/MID, sem votos KNN A/B. Esse tempo inclui o inventário inicial; não comprova que a primeira assinatura consumiu cinco minutos. Inference CNN isolada levou ~248ms, enquanto a etapa `inference_ms` totalizou ~16s, requer investigação de contenção externa.
- **Novo inventário específico C:** em cada início verifica SHA-256 real dos bytes de todos os PNGs, **sem confiar só no mtime**. Se o mesmo caminho/classe/luz/hash já estiver no cache, reaproveita o hash visual validado e evita CRC+decode duplicado. Arquivos novos/modificados passam pela validação completa de PNG antes de gerar assinaturas. Ambas cópias de pixels iguais rotuladas OK e NG são excluídas; links simbólicos não são usados. O inventário **não consulta categoria AOI para decidir rótulo**.
- O debug diferencia `inventory_elapsed_ms`, progresso `inventory_processed/inventory_total`, `build_signatures_elapsed_ms`, `inventory_reused_pixel_hashes` e cache de assinaturas. Arquivos rejeitados continuam identificados por motivo, e memória `LOADING` continua **sem votos**.
- **Preparo do cache fora do turno:** fechar o ODIN e executar `python -m src.services.knn_c_preload_cli` na pasta principal. O comando executa o mesmo warmup C, gera/reusa `reports/startup_regression/knn_c_signature_cache.json.gz`, imprime status READY/UNAVAILABLE e progresso detalhado; **não conecta XP, não escreve PNG, não treina modelo e não envia 0/1**. Código de saída 0 significa READY, 2 significa falha.
- O replay experimental enviado pelo operador (`knn_cnn_shadow_20261023_123909_221885.json`) encontrou 78 PNGs OK classificados NG pela CNN isolada e 8 PNGs NG classificados OK entre 953 elegíveis; 25 falsos NG poderiam ser enviados à revisão pela combinação conservadora, não automaticamente aprovados. A KNN visual seletiva sugeriu OK indevidamente para 1 PNG NG. O relatório é **somente por PNG**, com rótulo de pasta e sem holdout independente por evento. Portanto, a melhoria da KNN C não é certificação para liberar NG como OK.
- Produção, Sombra e Modo Teste mantêm **idênticos os critérios de veredito e comandos XP**. A melhoria acelera a preparação e expõe diagnósticos; não altera o checkpoint `c13ca329...`, limiares, KNN exata nem autorização 0/1.

---

## 23/10/2026 — KNN C resiliente, cache de assinaturas e auditoria de falsos NG

- Em `Modo Produção`, evento `63d53e8ef5b64049b407fe5fb16afb5d` recebeu CNN NG (score bruto `0.999850`) após SIDE, enquanto KNN C permanecia `LOADING`. O arquivo da estação tem registros OK parecidos, mas sem um banco C READY não há votos de similaridade e `NOT_FOUND` da KNN exata não significa falta de exemplos semelhantes.
- O carregamento assíncrono C deixou de ser tudo-ou-nada: cada PNG inválido, sem hash, rótulo ou iluminação confiável, ou com falha na assinatura é **excluído individualmente**. Se os mesmos pixels aparecerem em **OK e NG**, as duas entradas conflitantes são excluídas (nenhum rótulo arbitrariamente preferido); outros exemplos válidos permanecem elegíveis. Se todas as entradas forem inválidas, retorna `UNAVAILABLE` e somente REVISÃO.
- Descritores foco+geometria íntegros passam a ser salvos em cache local, em `reports/startup_regression/knn_c_signature_cache.json.gz` (JSON/gzip, **sem pickle**). Cada entrada é revalidada por caminho, classe, luz e **SHA do PNG original segundo inventário novo**, logo PNG modificado recalcula apenas sua própria assinatura e PNG removido deixa de ser consultado. Cache ausente/corrompido é ignorado; nunca é fonte de rótulos persistentes ou de decisão XP.
- O debug **KNN ESTRATÉGIA C** expõe `INVENTORY` / `BUILD_SIGNATURES` / `READY` / `UNAVAILABLE`, total de PNGs, número já processado, referências válidas, quantas vieram do cache, quantas foram excluídas, erros agrupados por motivo e até 12 caminhos problemáticos. `LOADING` continua **sem votos A/B**, não significa OK nem NG.
- Com o banco `READY`, a função `diagnose` existente fornece os **cinco vizinhos OK/NG reais por assinatura visual A e geométrica B**, motivos da sugestão e votos, sem depender do rótulo categorial da AOI. Sua atuação em Produção continua **somente como evidência para revisão**, sem nova aprovação automática, treino, alteração de pesos ou alteração na política `0/1`.
- O botão já existente **Comparar KNN + CNN (experimental)** gera um aprofundamento no JSON `false_ng_investigation`: lista os PNGs arquivados como OK que a CNN julgou NG, suas similaridades/vizinhos, sugestões de revisão e agrupamento **exploratório por vizinho mais próximo**. O agrupamento **não comprova event_id nem desempenho independente**; rótulos de pasta podem conter erro. Os resultados ainda não podem autorizar OK automático.
- Testes automatizados: PNG corrompido, conflitos de pixels entre OK e NG, preservação das referências válidas, alteração de PNG invalidando cache, cache incompleto, ausência de evidência, debug de andamento e inspeção histórica de falsos NG.

---

## 22/10/2026 — Falha falsa SIDE com KNN C em LOADING (Modo Teste)

- Evento de referência `26bfed78922e4fb3a58294a515149542`: operador identificou falso NG; CNN FALTANDO V2 score NG bruto `0.999865055`, par exato `NOT_FOUND`, KNN C `LOADING/MEMORIA_VISUAL_EM_PREPARACAO`, sem votos A/B (banco `reference_count=0`), conclusão antecipada SIDE em `1.91s` e TOP/MID dispensadas. `LOADING` não significa `KNN OK` nem `KNN NG`; a memória visual ainda não estava pronta.
- **Exclusivamente em Modo Teste**, se a SIDE CNN NEW_CNN NG verificada teria encerramento antecipado por score `>=0.97`, mas a KNN C está `LOADING/REVISAO` com motivo exato `MEMORIA_VISUAL_EM_PREPARACAO`, sem votos, adiar o julgamento final para TOP/MID, **sem esperar pelo carregamento** e **sem alterar o veredito NG para OK**. Preserva a hipótese anteriormente implementada quando A/B votam OK mas sugestões seletivas continuam REVISAO.
- Marcador de diagnóstico `detail.test_mode_side_knn_disagreement` informa `CNN_NG_KNN_C_LOADING_SEM_VOTO`, `knn_bank_status=LOADING`, votos/sugestões `null`; o painel e o debug distinguem explicitamente memória carregando de KNN A/B votando OK. O resultado multilight existente continua com revisão humana, sem liberação autônoma.
- **Modo Sombra e Produção permanecem intocados** — mesmo encerramento SIDE e mesmos comandos 0/1. Não há treinamento, mudança de checkpoint, alteração da memória persistente ou nova autorização XP. Nenhuma inferência de `FALHA FALSA` é declarada pelo estado LOADING.
- Testes cobrem a SIDE real, startup LOADING, ausência de votos, razão incorreta, banco indisponível, os três modos, botões bloqueados até TOP/MID, status/debug e regressões de CN​N.

---

## 22/10/2026 — Modo Teste investiga CNN NG × votos KNN A/B OK antes do encerramento SIDE

- Caso referência: evento `d0ce716762e64f66a81eef73b9b09296`, SIDE com CNN `NEW_CNN` / NG bruto `0.999865`, memória exata sem par (`NOT_FOUND`), KNN C READY com **voto A = OK** (similaridade `0.99309709`) e **voto B = OK** (`0.98159185`), mas **sugestões A/B = REVISÃO** e consenso C `REVISAO / SEM_SUGESTAO_CONFIAVEL`. Não existe autorização para transformar esses votos em OK.
- **Somente Modo Teste:** quando haveria encerramento antecipado SIDE, a CNN está com NG validado, o banco C está READY e **ambos os votos A/B são OK mas nenhuma sugestão seletiva é suficiente**, o ODIN registra `test_mode_side_knn_disagreement` e continua a automação TOP/MID. Desabilita botões manuais até o resultado multilight. O veredito CNN e seu score são preservados; TOP/MID entram na fusão física/memória existente e o resultado continua sujeito a confirmação do operador.
- **Produção e Modo Sombra:** comportamento SIDE original **intocado**, incluindo política XP e `0/1`; não há autorização nova nem alteração nos pesos/checkpoints/KNN/corte de 97%. Em Modo Teste a hipótese **não** altera o veredito: só impede a SIDE de saltar as outras iluminações quando faltam evidências seletivas.
- A Estratégia C passa a anexar os **cinco vizinhos A e B reais** (nome do PNG, classe OK/NG, similaridade, SHA), motivos seletivos individuais `reason_A`/`reason_B`, votos, scores ponderados e contraprovas OK/NG ao `detail.knn_c`. O debug do Windows XP e a seção multilight apresentam esses dados e o motivo de solicitar TOP/MID. Os números são semelhanças, não probabilidades industriais.
- Testes reproduzem o caso relatado, entradas incompletas/banco não pronto, sugestões contraditórias, ausência de confiança CNN, categoria rota não confiável, os três modos, sem comandos XP, persistência do veredito original e integridade do debug.

---

## 22/10/2026 — Correção do botão Comparar KNN + CNN

- Corrigido `ImportError: cannot import name '_limit_torch_threads'` na inicialização do worker. O validador existente fornece `configure_low_priority()`, que já limita as threads OpenCV/PyTorch e a prioridade da tarefa: nenhum helper adicional precisa ser importado.
- O replay operacional também deixa de tentar importar essa função inexistente, antes mascarada por um `except ImportError`.
- Teste de regressão executa o **entrypoint real** `python -m src.services.startup_regression.knn_cnn_shadow_worker --help`; `py_compile` não teria detectado a falta de uma função exportada.
- Sem alterações no checkpoint, KNN, scores, critérios de arbitragem, comandos 0/1 ou em Produção. A comparação continua somente diagnóstico.

---

## 22/10/2026 — Comparador KNN visual + CNN (EXPERIMENTAL, somente leitura)

- Em **TREINAMENTO • VALIDAÇÃO DO ACERVO**, botão **Comparar KNN + CNN (experimental)**. O processo `src.services.startup_regression.knn_cnn_shadow_worker` lê um inventário único, executa primeiro a **CNN FALTANDO V2 real e isolada**, depois a **KNN visual leave-one-out** já existente, com exclusão de próprio PNG/mesmo hash/event_id e prefixo de captura. Importa apenas os rótulos das pastas; não usa a KNN EXATA memorizada como oráculo de acerto sobre a própria base.
- A validação CNN passa a reportar `source_file_sha256` e `source_pixel_sha256` do inventário, além dos scores/checkpoints e rótulos. O comparador exige 100% dos mesmos caminhos, labels, luzes, categorias e hashes em ambos os diagnósticos; PNG comprovadamente inválido em ambas as análises aparece como exclusão explícita. Sem hashes ou dados incompletos **recusa comparar**; portanto JSONs antigos anteriores a este PR precisam ser regenerados pelo botão novo.
- Comparação A/B por **PNG**, nunca por evento físico: A) CNN isolada original; B) *guarded_conflict_to_review* mantém a CNN quando KNN visual aprova/concorda ou não tem evidência e converte **somente conflitos** em revisão (nunca faz NG→OK por KNN aproximada); C) *optimistic_knn_override_hypothetical* simula trocas de classe, inclusive NG→OK, **apenas para medir a exposição ao risco**, sem efeito operacional.
- Arquivos `reports/startup_regression/knn_cnn_shadow_*.json/.txt` incluem casos individuais, contexto de luz/categoria, discordâncias CNN NG × KNN sugere OK, CNN OK × KNN sugere NG, falsos NG convertidos em revisão, NG potencialmente protegidos da aprovação automática, indicadores NG→OK, OK→NG e revisões por opção. Os relatórios CNN e KNN fonte são também preservados.
- A KNN de similaridade é **temporária** e não equivale à correspondência exata em Produção; exclusão da própria consulta não evita correlação de lote sem `event_id`. As etiquetas das pastas podem incluir erros. Score CNN e similaridade não são probabilidades calibradas. O comparador **não altera** CNN, KNN persistente, treinamento, checkpoints, fusão, inspeção, política 0/1 ou XP e jamais autoriza substituição para Produção.
- Execução isolada com prioridade reduzida e opção Cancelar. CLI: `python -m src.services.startup_regression.knn_cnn_shadow_worker --root . --cancel-file reports/startup_regression/comparator.cancel` (criar a pasta reports antes, como a interface já faz). Conferir especialmente **NG→OK hipotéticos** antes de estudar qualquer ajuste operacional.

---

## 22/10/2026 — Diário de eventos e diagnóstico útil do acervo legado

- **Problema observado:** 1.042 PNGs arquivados, nenhum manifesto verificável e zero eventos qualificados. Não reconstruir peças pelo nome do PNG nem presumir que SIDE/TOP/MID do mesmo minuto pertencem à mesma inspeção.
- `src/services/event_observation_journal.py` registra **assíncronamente** metadados por `event_id` de eventos reais já julgados, com iluminações efetivamente presentes, hashes de pixels, checkpoint e score bruto por luz, veredito, fonte e decisão final. Só grava JSON em `reports/startup_regression/event_observations/`; **não salva PNG duplicado** e não altera o acervo. Não bloqueia comando XP; fila limitada descarta somente a anotação se estiver saturada.
- Origem da verdade: decisões automáticas entram com `AUTOMATIC_DECISION` e `expected_label=null`, **nunca** como verdade humana validada. Entrada de operador recebe `OPERATOR_INPUT`, ainda sujeita à qualidade da rotulagem. Falha de envio 0/1 automático não gera observação concluída.
- O replay agora admite SIDE-only quando o diário mostra apenas essa luz e encontra **o PNG original pixel-idêntico** no arquivo da classe/categoria/iluminação correspondente. Três luzes exigem os três PNGs originais. Como a fila mantém só imagens novas, uma captura excluída por similaridade pode ficar `EVIDENCE_NOT_RETAINED`; nenhum atalho associa fotos parecidas a um evento para inventar acertos.
- Para os PNGs antigos **sem event_id**, o botão *Replay operacional por evento* executa automaticamente um relatório **separado** da validação CNN/KNN por PNG já existente. Continua indicando **ZERO eventos**, mas agora fornece o resultado real do acervo histórico, com caminho do relatório e métricas rotuladas `PNG_ONLY_NOT_EVENT_ACCURACY`. Nenhuma taxa de acerto por peça é produzida sem vínculo.
- As 1.042 imagens antigas **não ganham event_id retroativo**. A captura de dados começa somente após esta atualização. Nenhum checkpoint, treino, gate 0/1, agente XP ou política de Produção é modificado.

---

## 22/10/2026 — Replay operacional por EVENTO (diagnóstico sem XP)

- O botão **TREINAMENTO • VALIDAÇÃO DO ACERVO → Replay operacional por evento** é diferente do antigo **Iniciar treinamento**: o antigo mede KNN/CNN por PNG; o novo avalia somente peças com **manifesto `visionx.archive_regression.v1` íntegro**, três links SIDE/TOP/MID, `event_id` não duplicado e SHA-256 válido. Nome, minuto, aparência ou categoria AOI **não comprovam** pertencer à mesma peça.
- Runner: `src.services.startup_regression.operational_event_replay_cli`. Reutiliza `build_side_early_decision`, `fuse_multilight`, as verificações físicas e a corroboração KNN no caso multilight; o núcleo do roteador offline carrega `FaltandoCNNLive`, `VerifiedKNNMemory` e estratégia C, em processo isolado de baixa prioridade. A análise encerra na SIDE somente se passar o mesmo gate; caso contrário, executa TOP e MID **do mesmo manifesto**. Simula a elegibilidade da política de Produção, mas nunca envia comando XP ou julga uma peça real.
- O replay **não recria** a temporização, o estado completo dos wrappers legados/UI, a aquisição XP nem decisões humanas originais; não é equivalência integral certificada, nem validação independente de imagens inéditas. Alguns registros históricos já existem na memória KNN e podem gerar correspondência in-sample. As pastas OK/NG são rótulos de arquivo, não confirmação pericial de cada peça.
- PNGs sem manifesto ficam expressamente **SEM COBERTURA POR EVENTO** e jamais contam como acerto, mesmo quando a CNN individual acerta. Se houver zero manifestos, o diagnóstico retorna **0 eventos qualificados**, sem inventar as 420 peças observadas ou misturar imagens de minutos próximos.
- Relatórios somente leitura dos dados originais em `reports/startup_regression/operational_event_replay_*.json/.txt`. Registram cobertura, decisões por evento, rota SIDE/MULTILIGHT, cada score/checkpoint e NG→OK/OK→NG/revisão, além de limitações. Cancelamento preserva relatório parcial e não trata eventos ausentes como aprovados.
- Para executar pela CLI no computador ODIN (sem XP): `python -m src.services.startup_regression.operational_event_replay_cli --root .`. O botão visual usa o mesmo comando com cancelamento e subprocesso. **Não treina, não promove checkpoint e não altera a política de produção.**

---

## 21/10/2026 — SIDE reconhece imagens semelhantes já arquivadas

- Na SIDE antecipada, o roteador KNN consultava apenas pares gabarito/teste **pixel-idênticos** e nunca executava a busca visual multilight. No evento `bc6ad9a1a1c54ff0a36a53c35134e1ad`, havia 2.800 registros indexados, nenhum par exato e nenhum resultado de consulta visual aproximada.
- `src/services/archive_visual_presence.py` lê os PNGs completos de `public/ng_archive` e `public/ok_archive` através de worker assíncrono e reutiliza as **mesmas assinaturas conservadoras** da deduplicação visual já existente. Compara categoria/iluminação, mantém índice em RAM, incorpora novos PNGs sem reler os antigos e suporta nomes históricos com sufixo `_2`/`_3`.
- O veredito SIDE é publicado sem aguardar o arquivo. Enquanto a consulta ocorre, o cartão exibe **CONSULTANDO ACERVO**; se só uma classe contiver imagem semelhante, **VI SEMELHANTE**, indicando NG ou OK; se ambas contiverem imagens semelhantes, **ACERVO AMBÍGUO**; sem match, **SEM PAR EXATO**. Atualização Qt é vinculada ao evento ainda ativo para nunca contaminar a próxima peça ou um evento já julgado.
- A identificação é **visual do arquivo PNG**, não identidade KNN exata e nem rótulo humano validado. O arquivo pode conter rótulos incorretos. A consulta não modifica classificação, CNN, pesos, memória persistente, política de produção, comando 0/1, julgamento do XP ou captura de TOP/MID.
- A leitura é limitada a uma thread Win32 de prioridade de background, sem bloquear o julgamento. Testes incluem NG conhecido, PNG com pequena variação, concorrência OK/NG, outra categoria/luz, foco visual distinto, arquivos novos, ausência do acervo e prevenção de resultado atrasado após decisão.

---

## 21/10/2026 — Acervo visual seletivo: não repetir quase a mesma imagem

- Arquivos OK/NG são preservados **somente para capturas novas**: além da igualdade SHA-256, os workers agora aplicam deduplicação visual conservadora por mesma categoria AOI e iluminação, exigindo semelhança simultânea de tela, gabarito, teste e mapa de diferenças. A verificação ocorre apenas na fila assíncrona, sobre os PNGs originais completos. Não bloqueia recebimento de imagens nem decisão XP e não cruza os acervos OK e NG.
- O índice é recuperado no startup a partir de PNGs existentes, inclusive nomes com sufixo `_2`/`_3`. Não apaga fotos ou registros antigos, não modifica dataset, pesos CNN, fingerprints usados pelo KNN exato nem o observador do acervo. Imagens distintas e casos duvidosos continuam arquivados.
- **NUNCA VI** não era evidência de primeira ocorrência: significava apenas `NOT_FOUND` de um par pixel-idêntico. O texto agora é **SEM PAR EXATO**, preservando o estado interno `NUNCA_VI` para compatibilidade, e continua sendo **VI SEMELHANTE** apenas quando a memória visual efetivamente reportar exemplos. A UI não afirma que leu imagens similares que a rota SIDE antecipada não consultou.
- Reproduzido o problema observado: capturas próximas em horas distintas que divergem poucos pixels devem ser bloqueadas sem reduzir o cuidado com pequenas diferenças reais. A similaridade calculada é critério de economia do arquivo, jamais rótulo/corroboração para aprovar ou rejeitar uma peça.

---

## 21/10/2026 — Tempo de análise como terceiro cartão flutuante

- Removido o cartão permanente de **TEMPO DE ANÁLISE** do cabeçalho, preservando o layout responsivo do título e seletor de modo para notebooks e telas grandes.
- `src/ui/analysis_time_feedback.py` mostra o tempo final já medido e registrado em `detail.analysis_time_seconds`, como cartão de resultado abaixo do veredito e da iluminação atual. Nenhuma contagem é mostrada para a SIDE provisória; o tempo aparece somente após a conclusão do evento com uma ou três iluminações.
- Ao julgar OK/NG, o cartão segue o mesmo fade-out sincronizado dos outros avisos; ao descartar ou receber a próxima peça, desaparece no reset. Os tempos do relatório de debug permanecem inalterados. Não modifica a inferência nem comandos XP.
- Novo teste Qt offscreen exercita duração inválida, SIDE parcial/final, descarte, decisão, sincronismo e ancoragem em notebooks e monitores amplos.

---

## 21/10/2026 — Encerramento SIDE independente do nome do defeito AOI

- Corrigida a elegibilidade da SIDE experimental: a CNN FALTANDO V2 já era compartilhada por **FALTANDO, INVERTIDO, EMBORCADO e DESLOCADO**, mas `_eligible_trial_side_for_review` e o gate de revalidação de Produção exigiam literalmente `FALTANDO`. Agora o escopo é verificado por `uses_faltando_v2` e a categoria AOI observada deve coincidir com a categoria registrada pela CNN (aliases canônicos).
- Evento real reproduzido: `7f3e2cfb61f944e0b9c50dafe9ae0170`, categoria AOI `INVERTIDO`, SIDE NG `0.9999839067459106`, mas aguardou TOP/MID. Agora um resultado elegível pode terminar em SIDE e gravar `skipped_lights=[TOP,MID]`, sem inventar capturas das outras luzes.
- A categoria emitida pela AOI é contexto de roteamento, não rótulo de defeito verdadeiro. Continua exigido checkpoint trial verificado, inferência OK, score e veredito binário coerentes e ausência de conflitos. Em Modo Produção a política já existente autoriza `0/OK` ou `1/NG` após apresentação, revalidação e tempo de pausa; Teste/Sombra não transmitem 0/1. **MUITO ADESIVO e categorias fora dessa CNN não herdam a exceção trial.**

---

## 21/10/2026 — Decisão automática seletiva do checkpoint experimental SIDE

- A regra de Produção pode autorizar **0/OK ou 1/NG** para o checkpoint CNN FALTANDO V2 experimental identificado por SHA somente quando uma captura SIDE terminou antecipadamente e a inferência local, o score reportado (>=97% para a classe escolhida), o veredito binário, o marcador SIDE, a categoria e a ausência de conflitos são revalidados integralmente. A marca de revisão herdada do ensaio permanece na telemetria, mas não bloqueia esta exceção específica da política de Produção.
- O controlador da Produção apresenta a inspeção e deixa **5 segundos adicionais** para Space pausar antes de transmitir o único comando ao XP. A política é reavaliada no envio; troca de modo/peça, conflito, falha de transporte ou comando duplicado não é automaticamente ignorado. Em Teste e Sombra não há envio automático.
- Os **19 falsos NG históricos** permanecem nos relatórios como evidência do ensaio; não bloqueiam sozinhos a exceção solicitada. Score da CNN **não é probabilidade calibrada** e a aprovação em dados independentes da linha não foi aferida pelo CI. Não altera os pesos da CNN, o agente XP nem o protocolo de teclado. Confirmar operação na estação após o merge.

---

## 21/10/2026 — Cópia de imagens do evento com uma ou três iluminações

- **Copiar imagem** funciona tanto para captura concluída na SIDE com TOP/MID dispensadas quanto para um evento completo SIDE/TOP/MID; compõe somente as iluminações realmente capturadas.
- A cópia SIDE isolada requer `side_early_exit` finalizado e imagem original do mesmo evento. Em ciclos completos mantém o composto SIDE/TOP/MID sem redimensionamento. Não mistura frames de eventos diferentes e não disponibiliza montagem multilight incompleta.
- O rótulo, prévia e status dos controles acompanham 1 ou 3 capturas.

---

## 21/10/2026 — SIDE NG experimental com revisão, e estabilidade do viewport

- A captura pode terminar já na SIDE para um NG conclusivo do checkpoint experimental FALTANDO v2 (97,70%), quando a inferência local foi válida, o score NG reportado é >=97%, o veredito é consistente, a revisão decorre do próprio checkpoint e não há conflito KNN. TOP/MID são dispensadas **somente como captura**, não se atribuem evidências dessas luzes.
- O resultado antecipado permanece `DEFEITO REAL` com `production_review_required=True`, `operator_review_required=True` e `side_early_exit.production_auto_allowed=False`. A política do XP continua exigindo confirmação humana, inclusive em Produção; a estratégia C continua precisando de três luzes para liberação supervisionada.
- O viewport das imagens multilight mantém `sizeHint` / `minimumSizeHint` independentes do pixmap escalado e evita renderizar repetidamente no mesmo tamanho, impedindo que a troca de escala altere a própria geometria que originou o resize. Confirmar estabilidade na estação industrial.

---

## 19/10/2026 — Encerramento antecipado pela SIDE com confiança reportada >=97% (em validação)

- No fluxo de rede, após inspecionar SIDE, o ODIN conclui o ciclo **sem comandar/capturar TOP e MID** se o resultado for `DEFEITO REAL` ou `FALHA FALSA`, o score local estiver no intervalo `[0.97, 1.0]`, os campos `is_defect` e `verdict` concordarem, e não houver conflito, falha técnica ou exigência local de revisão.
- Para `KNOWN_KNN`, é necessária correspondência exata verificada e rótulo consistente; para `NEW_CNN`, é necessária inferência `INFERENCE_OK` com checkpoint verificado, sem checkpoint experimental de revisão obrigatória. Sem elegibilidade, a sequência `SIDE → TOP → MID → SIDE` permanece inalterada.
- A confiança é **score reportado pelo motor, não garantia estatística de 97% de acerto**. Como TOP/MID não corroboraram, o resultado antecipado continua sem garantia estatística de acerto. No Modo Produção, quando o contrato SIDE antecipado é válido, o controlador preserva a apresentação com rolagem e pode enviar `0/OK` ou `1/NG` sem confirmação humana. Em conflito, revisão, checkpoint bloqueado ou marcador inconsistente, não envia decisão automática. O Modo Sombra mantém a decisão humana no XP.
- O mesmo `event_id`, os dados da SIDE e o tempo do ciclo são preservados. `detail.side_early_exit` (e `decision.side_early_exit` no debug) identifica regra, limiar, score, veredito, luz analisada e luzes dispensadas. Não inventar evidências TOP/MID.
- Os testes novos cobrem limites, NG/OK, incerteza, memória exata, CNN verificada, captura dos três modos e verificação da elegibilidade de decisão automática. Necessário confirmar na AOI real, sobretudo casos NG difíceis e falsos OK, antes de considerar esse atalho operacionalmente validado.

---

## 15/10/2026 — Lentidão progressiva de inspeções: correção operacional confirmada (PR #39 e #40)

**Estado na estação ODIN (relato do operador em 15/10/2026): RESOLVIDO.** Após atualizar a branch `central` com o PR #40, o operador testou o programa e confirmou: **"deu certo"**. Essa é a confirmação operacional da correção da lentidão progressiva, não um benchmark cronometrado novo; o tempo médio, percentis e estabilidade em operação prolongada não foram informados.

**Histórico e medição antes da correção final:**
- A lentidão crescia entre análises consecutivas: um ensaio anterior atingiu **61,62 s** (categoria FALTANDO), com **25,73 s SIDE** e **22,13 s TOP** reconstruindo o índice legado KNN.
- No quinto evento observado após o PR #39 (`1f08c66a7c8d45879cfd7214586ae33e`, categoria INVERTIDO, Modo Teste), o ciclo SIDE→resultado consumiu **18.662,96 ms**. Somente a consulta KNN da SIDE custou **6.148,60 ms**, sendo **5.668,38 ms** de reconstrução; apesar do warmup `ready` de **12.693,05 ms**, a consulta não reutilizou o índice. Foram **151 `legacy_cache_misses`** e 10 hits entre 161 candidatos na SIDE. TOP e MID registraram `warmup.state=invalidated`, motivo `orchestrator_reload_memory`. A inferência neural CNN não era o principal gargalo (**42,13 ms SIDE**, **44,78 ms TOP**, **64,22 ms MID**).
- O caminho de persistência assíncrona `DecisionPersistenceQueue` acionava `orchestrator.reload_memory()` após cada decisão gravada. A recarga completa revarria JSONs do legado, substituía registros KNN e invalidava o índice já aquecido. Registros legados inelegíveis também eram novamente auditados porque o cache só guardava entradas positivas.

**Correções incorporadas:**
1. **PR #39**, commit `65f5e9a9fd1554cd9255cc4e29b582877c437336`: índice identificado por atributos relevantes dos registros, e cache de auditorias verificadas com observação dos arquivos JSON/PNG em vez de dependência em `id(record)`.
2. **PR #40**, commit `717bc2fb7999ca917d9dd6582a3913a524d2693c`: `src/services/decision_persistence.py` registra os caminhos JSON efetivamente persistidos e chama a ingestão incremental, evitando recargas integrais no fluxo normal de decisão. `src/core/experts/knn_expert.py` incorpora/substitui somente esses registros, preservando as assinaturas persistentes. `src/core/verified_memory_router.py` atualiza os índices de forma coordenada, mantém cache de auditorias rejeitadas enquanto as fontes não mudam e reconfere registros positivos antes de usar `KNOWN_KNN`.
3. O fallback para `reload_memory()` permanece em casos de falha da atualização incremental; mudanças de conteúdo, registros novos/removidos fora do fluxo rastreado e conflitos OK/NG não podem autorizar aprovação por memória obsoleta.

**Validação:** dez verificações GitHub Actions passaram no PR #40, incluindo `tests/test_knn_incremental_inspection.py`, consultas por categoria sem Board/Parts, cinco decisões consecutivas sem recarga integral, conflitos de rótulo, alterações de PNG e persistência multilight parcial. **A confirmação real fornecida pelo operador foi positiva após a integração.** Não há números novos para afirmar um tempo fixo de inspeção; manter medição por evento com `verified_memory_timing.index_reused`, `index_build_ms`, `legacy_cache_hits`, `legacy_rejected_cache_hits`, `legacy_cache_misses` e `cycle_side_to_result_ms` se a latência voltar a subir.

**Escopo preservado:** nenhum ajuste de pesos/limiares CNN, fusão multilight, OCR, comandos XP 0/1 ou política de revisão e supervisão humana. A recuperação KNN continua condicionada a par visual exato e origem válida, nunca a similaridade aproximada.

---

## 14/10/2026 — Acervo KNN em segundo plano sem competir por prioridade com AOI (PR #25)

No evento `0fa093f9dcf344eeb2c5997b9671ec8a`, a inspeção FALTANDO em Modo Teste atingiu **25.611,67 ms**. O observador KNN registrou trabalho concorrente ao longo de **8.516,29 ms SIDE**, **1.827,53 ms TOP** e **10.929,92 ms MID**, alternando entre `extracting_png` e `enumerating_files`. Até essa medição, havia completado **57 varreduras**, com **zero importações novas** na sessão. OCR SIDE demorou **6.996,75 ms** em quatro subprocessos, recuperação Parts inválida; MID teve recortes **4.067,32 ms**, geometria **2.489,46 ms**, inferência **3.056,21 ms**, renderização **992,54 ms**. Os tempos são medições sobrepostas e a coincidência não comprova causalidade.

**Mudanças limitadas à thread do observador automático de diretórios OK/NG:**
- Em Windows 10/11, o próprio worker chama `SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_BEGIN)` no início e `...END` ao terminar, sem baixar a prioridade do **processo** nem das threads de captura/UI/CNN. O Windows reduz a prioridade de recursos CPU, disco e memória dessa thread. A chamada não exige privilégio de administrador; em Linux ou erro do sistema segue com prioridade normal. O estado é observável via `activity().background_priority_applied`. Bibliografia técnica: [Microsoft, SetThreadPriority](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-setthreadpriority).
- A enumeração `_list_files()` troca `Path.rglob/is_file/resolve` repetidos por `os.scandir()` recursivo, aproveitando metadados do sistema e **não seguindo links simbólicos de arquivos ou pastas**. Mantém filtros de PNG e ordenação determinística, validação forte de conteúdo no `_inspect_png` e integridade SHA antes da importação. Diretórios externos não são incorporados.
- Mantém `poll_interval=1s`, `notify` imediato, `batch_size=24`, regras de retry/settle, detecção de imagens copiadas manualmente, memória append-only, rótulos OK/NG via pasta e refresh de RAM. Não suspende a varredura nem reduz a correção da memória.
- **Limites:** subprocessos Tesseract iniciados pelo extractor podem ter agendamento próprio, então a prioridade da thread isolada não garante controlar toda a carga. A melhoria industrial em tempo SIDE→resultado precisa ser medida novamente em sequências, inclusive verificando a importação de arquivos novos.

Testes cobrem diretórios aninhados, ordenação, rejeição de symlinks/arquivos não PNG, chamadas Win32 BEGIN/END, escopo à thread e restauração ao fechar worker; pipeline de testes de persistência passa a rodar em PR. Nenhuma alteração em OCR de produção, CNN, KNN exato, decisões 0/1, gate XP, imagens de debug ou treinamento.

## 14/10/2026 — Terceiro ensaio pós-PR #23: lentidão intermitente de MID e observador do acervo

No terceiro ensaio em **Modo Teste** (evento `ff9346b04cc94043921989cfe8cc134d`) o ciclo SIDE→resultado durou **13.920,15 ms**. Gate anterior→SIDE **611,82 ms**, apenas 2 frames estáveis sem backlog; OCR SIDE **1.143,78 ms** com uma chamada e `Parts=D10~5` reconhecido na leitura geral; recortes SIDE 249,85 ms. O principal pico foi em **MID**: recortes **1.986,49 ms**, PNGs de debug **761,74 ms** de 10 imagens, geometria **1.357,12 ms**, inferência dos especialistas **2.272,48 ms** e renderização **1.014,06 ms**. A CNN pré-carregada em MID consumiu **1.647,21 ms**, com 783,44 ms preparando tensores e 860,52 ms no forward, contra 62,12 ms SIDE e 72,11 ms TOP (10 threads PyTorch). Essas fases incluem sobreposições; não somá-las ao total.

O observador de memória `KNNArchiveAutoMemory` varre diretórios em thread paralela a cada 1 s, valida arquivos, calcula SHA-256, extrai dados de PNGs e por vezes atualiza `memory.json`. Pode competir com processamento MID, mas **não há prova de coincidência no log existente**. Este PR adiciona apenas telemetria passiva de observabilidade, sem criar nenhuma espera:

- A thread do acervo expõe `scan_active`, `phase` (enumeração/hash/extração/persistência/refresh), `busy_total_ms` acumulado, `scan_count`, `last_scan_ms` e `imports_this_session`, sem gravar nomes de peças ou caminhos.
- O perfil SIDE/TOP/MID captura o estado no recebimento do frame e após os passos da análise, reportando `busy_overlap_ms`: **sobreposição temporal de atividade do worker**, não tempo de CPU nem afirmação causal.
- Instrumentação com travas curtas, nenhum scan adicional, sem novas leituras ou escritas em disco e nenhum subprocesso OCR novo.
- A distinção entre apresentação visual do veredito e emissão automática continua importante: este caso teve SIDE e TOP NG, MID OK, consenso `REVIEW` e `cnn_v2_supervised_auto_eligible=false`. O controlador de Produção exige intervenção humana; isso é independente do tempo.

**Fora do escopo:** mudar número de threads PyTorch, pausar a sincronização, mudar decisão de defeito, silenciar PNGs, modificar regras do OCR, memória persistida, classificação CNN/KNN ou comandos XP. Próxima medição em Modo Teste deve enviar o debug do terceiro ciclo ou posterior, procurando `Observador KNN: atividade simultanea estimada` na MID para testar a hipótese de contenção de recursos. O resultado não será garantia de redução de latência.

## 14/10/2026 — Perfil de recortes SIDE e gravações PNG (PR #23)

Sexta inspeção FALTANDO em Modo Teste: **13,743 s** SIDE→resultado e **2,176 s** gate→próxima SIDE (ante 20,018 s e 19,541 s na terceira). O PR #22 mostrou funcionamento: **4 frames SIDE estáveis**, 2 adiamentos de socket, `backlog_release_with_pending=true`. A correção do índice KNN também segue ativa (reconstrução direcionada na faixa de milissegundos, mesmo com `orchestrator_reload_memory`).

O novo gargalo de SIDE foi **6.904,93 ms** de extração: **4.422,25 ms** OCR (4 chamadas Tesseract, `directed_candidates_invalid`) e **2.482,68 ms** localização e recortes. O método `_extract_photo` grava diversos arquivos de debug PNG no modo Teste, mas o perfil antigo não permitia distinguir custo de processamento de custo de escrita no disco.

Este PR **somente acrescenta telemetria passiva** para capturas externas:
- `bars_detect_ms`: cópia inicial/máscaras/detecção de barras;
- `sample_crop_ms`: recorte gabarito azul, incluindo os PNGs de debug gerados nele;
- `test_crop_ms`: recorte teste vermelho, incluindo os PNGs de debug gerados nele;
- `debug_png_write_ms` e `debug_png_write_count`: soma das durações e número de tentativas de gravação PNG, **subetapas sobrepostas**, não somar a `layout_crop_ms`.
- Continua registrando `layout_crop_ms`, `ocr_ms` e `extraction_ms` sem alteração no contrato. Inclui dados no debug multilight e mantém isolamento entre capturas.

**Nenhum PNG deixa de ser escrito**, nenhum processamento passa a rodar em paralelo, nenhuma imagem é modificada, e OCR/CNN/KNN, comunicação XP, estabilidade de frames e decisões 0/1 permanecem exatamente iguais. A próxima medição em Modo Teste distinguirá custo do disco de custo de processamento, antes de propor otimização que afete evidências industriais. É importante **não concluir** que os 2,48 s foram causados pelas gravações sem medir `debug_png_write_ms`.

## 14/10/2026 — Diagnóstico de latência XP por backlog contínuo (PR #22)

Depois de corrigir o índice KNN no PR #21, o operador mediu sucessivamente **5,22 s**, cerca de **6 s** e **20,02 s** por ciclo FALTANDO (Modo Teste). O terceiro debug confirmou índice KNN SIDE/TOP/MID reconstruído em apenas **5,14/1,52/2,93 ms**, mas OCR SIDE com **quatro subprocessos** Tesseract (total **4.903,47 ms**, `Parts` com recuperação `directed_candidates_invalid`). O log também registrou **19.540,84 ms do gate anterior à SIDE** e **31 frames SIDE com a mesma assinatura ao longo de 18.789,38 ms**; o intervalo entre os *últimos* dois frames foi só **200,23 ms**. A etapa `stability_ms` mede o intervalo completo desde o primeiro frame daquela sequência, incluindo espera por coalescing, e não significa que o teste de dois frames tenha exigido 18 s.

O receptor sempre verificava `select.select(..., timeout=0)` e **adiava indefinidamente** uma imagem já estável enquanto o XP mantivesse outra conexão na fila. Sob fluxo contínuo, a condição `pending` pode nunca zerar.

A correção mantém: `STABLE_REQUIRED_FRAMES=2`, assinatura visual e limiares anteriores, reinício da contagem ao mudar imagem, verificação de imagem central/duplicata, reserva atômica, bloqueio do gate e 350 ms de *settle* TOP/MID. A fila ainda tem prioridade no início; depois de **4+ frames visualmente iguais** por pelo menos **650 ms**, a SIDE estável pode seguir mesmo com novas conexões aguardando. Isso impede starvation sob stream constante sem aceitar dois frames divergentes. O debug registra `backlog_deferrals`, `backlog_release_with_pending` e mantém `stable_frame_count` para validar o efeito.

**Segurança/limites:** um socket pendente ainda pode conter um frame mais novo que o último recebido; a entrega após estabilidade reforçada é política temporal, não prova absoluta de atualidade. A detecção de epicentro e regras de julgamento permanecem, mas a alteração de transporte requer validação com o XP real e diferentes ritmos/peças antes da liberação em Produção. Não altera OCR, categoria, 0/1, checkpoint CNN, índices KNN ou arquivo persistente.

Para confirmar, enviar um novo debug após integração: comparar `previous_gate_release_to_side_ms`, `stability_ms`, `stable_frame_count`, `backlog_deferrals`, `backlog_release_with_pending`, OCR subprocessos e `cycle_side_to_result_ms`. Medir separadamente espera entre peças e duração SIDE→resultado. A segunda frente de otimização será a recuperação de `Parts`, **sem** descartar identificadores ambíguos nem suavizar o parser de produção sem referência humana.

## 14/10/2026 — Índice KNN com atualização persistente e consulta direcionada (PR #21)

- **Diagnóstico real:** ciclo FALTANDO em Modo Teste levou 81,246 s, após 5,438 s na medição anterior. Reconstrução de índice KNN em SIDE **20.177,83 ms**, TOP **27.244,66 ms**, e fila Qt MID **14.535,56 ms**. O OCR SIDE foi 2.066 ms e não explica a regressão. Checkpoint CNN original verificado, com `INFERENCE_OK` em SIDE/TOP/MID.
- **Causa estrutural:** `KNNExpert.refresh_archive_memory()` substitui as listas de assinaturas após importar imagens em `memory.json`. O índice verificado usava `id(signatures_ok)`, `id(signatures_ng)` e total de registros como identidade; mesmo quando só os registros `archive_persistent` mudavam, reconstruía todos os pares JSON/PNG legados. Além disso, `reload_memory()` após uma decisão humana invalida legitimamente o índice, trazendo outra reconstrução no caminho da inspeção.
- **Correção:** `VerifiedKNNMemory` agora identifica somente os **objetos legados** (não os itens persistentes) para reaproveitar o índice, enquanto o arquivo persistente continua sendo consultado/validado em **toda** inspeção. Após invalidação legítima ou nova entrada legada, a consulta síncrona cria somente o índice do escopo solicitado `categoria/luz/Parts`, checando integralmente JSON, fonte humana e ambos os PNGs de cada candidato; não relê outros componentes. O pré-aquecimento explícito mantém o índice integral e substitui índice parcial com segurança.
- **Segurança:** sem igualdade exata verificada de imagens e dados, não existe `KNOWN_KNN`; conflitos persistentes/legados permanecem `REVISÃO OBRIGATÓRIA`. Não há alterações em limiares, regras de produção/0/1, CNN, OCR, estabilidade de captura XP, treinamento ou arquivos da memória. Perfis novos: `legacy_index_record_count`, `archive_persistent_record_count`, `index_scope`, `scope_candidate_record_count`, `index_rebuild_reason`, motivo do estado `invalidated`.
- **Limite:** o desempenho real deve ser confirmado na estação com novos ciclos. O relatório aponta também fila Qt MID de 14,54 s e lentidão de CPU em SIDE/TOP; a mudança KNN não comprova eliminar contenção de CPU/RAM causada por workers concorrentes. Verificações de regressão em `tests/test_verified_memory_router.py`, incluindo milhares de registros legados não relacionados, troca durável, conflito e warmup parcial/integral.

## 14/10/2026 — Benchmark OCR offline sem alterar produção (PR #19)

O novo comando `python -X utf8 -m src.services.aoi_ocr_benchmark --images "public/debug_ocr/frame_completo.png" --repeats 3 --output "reports/startup_regression/ocr_benchmark/ensaio_01.json"` testa o Tesseract original contra escalas 2/3/4/5 e pequenos recortes **usando as mesmas capturas AOI integrais**. Registra tempos, SHA-256 dos frames e divergências por `Board`, `Parts`, `Value` e categoria, chamando o parser operacional real. Permite manifesto JSON com valores conferidos pelo operador para comparação; igualdade com o controle OCR pode reproduzir erros antigos e não prova identidade correta. Recusa baseline instável entre rodadas. **Nenhum candidato é ativado**, nem muda a operação XP/0/1/produção/KNN/CNN. Rodar fora da inspeção, em período ocioso, e auditar ambiguidades como `I/1`. Instruções e manifesto: `docs/AOI_OCR_BENCHMARK.md`.

## 14/10/2026 — Hipótese de roteamento por categoria, SOMENTE SIMULAÇÃO

- A auditoria do candidato `0,50` detectou 5 NG previamente liberados que passam a 3 NG conclusivos + 2 revisões, porém criou 7 falsos NG e 2 revisões em exemplos OK DESLOCADO. Todos os problemas novos estão em `DESLOCADO`; não houve outra regressão indicada pelas transições.
- `src/services/faltando_cnn_regression_triage.py::simulate_category_route` simula apenas por cálculo das **transições já medidas no mesmo acervo**, sem CNN/OCR: para `FALTANDO`/`INVERTIDO`, usar as classificações do candidato; para `DESLOCADO`/`EMBORCADO` e outras categorias, usar a CNN original. **Projeção retrospectiva:** 208 `PASSOU`, 0 `ERRO_CLASSIFICACAO`, 3 `REVISAO` em 211 elegíveis, nenhum NG→OK ou OK→NG conclusivo. Uma parte dos 211 exemplos participou do treinamento.
- **NÃO É resultado executado no roteador real.** A hipótese só poderá seguir a uma implementação de **roteador experimental SOMBRA**, se autorizado, após conferência humana dos casos OK e validação de roteamento de categoria/OCR (com fallback obrigatório em divergências), pares novos não vistos e independência por evento/peça física. `routing_deployed=false`, `production_approved=false`. O modo normal permanece intocado e o candidato não foi promovido.
- Campo automático `category_routing_counterfactual` agora aparece no JSON da triagem; o botão de manutenção **Analisar regressões do último relatório (sem reprocessar)** também exibe a projeção com advertência. Testes garantem que esses totais não impliquem ativação.

## 14/10/2026 — Diagnóstico de regressão integral CNN FALTANDO V2 (sem treino)

- Operador executou `comparacao_acervo_cnn_peso050_20261014T112314_497309Z_06e85a.json`: 221 PNGs; CNN elegível 211, fora escopo 10. Base (SHA `6e4a31e8826d7b2afa18fbecb579a4d8979067713faa032d329f37f54729b599`) fez 205 `PASSOU`, 5 NG→OK, 1 revisão, 0 OK→NG. Candidato 0,50 (SHA `9b94d40b46f9bd1b1930e5ee405244da43e7ad688a2fb473c492947b78271107`) fez 200 `PASSOU`, **0 NG→OK, mas 7 OK→NG e 4 revisões**. Das 5 NG perigosas anteriores, 3 passaram a NG conclusivo e 2 a revisão. **Todas as regressões de OK são de DESLOCADO**: 7 OK→NG e 2 novas revisões, concentradas em SIDE (8) e TOP (1); um evento de 09/10 tem SIDE/TOP, mas não unir por horário sem verificar event_id real.
- Conclusão: candidato 0,50 **REPROVADO para produção** apesar do gate interno `117/117` e `9/9`. As 117 amostras do treinamento histórico **não equivalem** às 211 elegíveis do arquivo; amostras OK DESLOCADO foram esquecidas na nova otimização. Causa detalhada ainda exige revisão dos casos, a simples concentração DESLOCADO não prova causa.
- Código `src/services/faltando_cnn_regression_triage.py`: recebe comparativo completo já gerado, valida schema, integridade das contagens e transições; mede novos falsos NG em OK, falsos OK em NG, novas revisões de exemplos `PASSOU`, perdas de acertos conclusivos. Qualquer regressão reprova o gate **somente do acervo**, mesmo que o treino tenha gates verdes. Apresenta diagnóstico por categoria e cria fila de conferência humana **PENDING**, sem transformar rótulos de pasta em supervisão automática.
- O comparador principal `faltando_cnn_candidate_archive_validation.py` passa a incluir `regression_triage` em futuros relatórios. Para report já gerado, na manutenção `Corrigir julgamento`, botão **Analisar regressões do último relatório (sem reprocessar)** gera `reports/startup_regression/cnn_candidate_validation/triagem_regressoes_cnn_*.json` em segundos, sem executar OCR/CNN e sem tocar pesos ou arquivos. CLI alternativo: `python -m src.services.faltando_cnn_regression_triage --root C:\visionx-neural-main --report reports\startup_regression\cnn_candidate_validation\comparacao_acervo_cnn_peso050_20261014T112314_497309Z_06e85a.json`.
- Próximo passo: operador **conferir manualmente imagens OK DESLOCADO regredidas e seus pares gabarito/teste/event_ids físicos**; só então, com novo consentimento, preparar dados difíceis supervisionados com separação por peça de treino/validação, sem vazamento de imagens. Nenhum novo treino, checkpoint promovido, alteração de limiares, KNN, XP ou acervo ocorre nessa etapa.
- Testes de regressão: `tests/test_faltando_cnn_regression_triage.py` e workflows Windows de manutenção/recuperação.

## 13/10/2026 — Correção de UnicodeEncodeError cp1252 na validação offline CNN 0,50

- Problema real na estação Windows Python 3.14: na janela de manutenção, **Validar candidato CNN 0,50 contra acervo completo**, o subprocesso `interactive_training_validation.validate` importa `AOIPairExtractor` -> `ScreenMonitor`. `screen_monitor.py` imprime `✅ Tesseract encontrado`; com stdout `cp1252`, o processo terminava em `UnicodeEncodeError` ANTES da inferência da primeira imagem.
- Solução localizada em `src/ui/archive_label_correction_ui.py::_launch_worker`: iniciar **todos os workers offline de manutenção** com `python -X utf8 -u -m ...` e `QProcessEnvironment` explícito `PYTHONUTF8=1`, `PYTHONIOENCODING=utf-8`. A UI já decodifica logs capturados com UTF-8. Evita depender do idioma/codificação do terminal PowerShell, sem modificar o console global nem a rotina OCR/XP.
- Regressão Windows `tests/test_archive_label_correction_ui_encoding.py` cria um QProcess real, força `PYTHONIOENCODING=cp1252` e `PYTHONUTF8=0` no ambiente pai e verifica a impressão de `✅` com saída UTF-8, saída normal (código zero), sem alteração do ponteiro `live_active.json`. Workflows `archive-label-correction-tests.yml` e `faltando-cnn-recovery-tests.yml`.
- Para retomar: após `git pull origin central`, reiniciar `python main.py`, abrir novamente **Corrigir julgamento** em manutenção e repetir **Validar candidato CNN 0,50 contra acervo completo (sem ativar)**. Nenhum retreinamento nem nova retificação necessários. Relatório `reports/startup_regression/cnn_candidate_validation/comparacao_acervo_cnn_peso050_*.json` somente após avaliação completa. Checkpoint de produção, KNN, datasets e política do XP inalterados.

## 13/10/2026 — Validação operacional do candidato CNN 0,50 no acervo completo (somente leitura)

**Motivo:** a comparação do peso auxiliar por iluminação, sete épocas, mostrou 9/9 defeitos NG dos 3 eventos corrigidos e 117/117 capturas históricas com o candidato \`0,50\`; os nove NG e 117 capturas fizeram parte do treinamento/replay, **não** são teste independente. Os novos scores de FALTANDO 12:53 TOP (~0,853) e MID (~0,666) estão entre 0,10 e 0,90: no ODIN **operacional são REVISÃO**, apesar de o treino considerá-los NG usando 0,50.

**Nova avaliação offline, SEM ativação de pesos:**
- Na janela de manutenção acessada por \`TREINAMENTO • VALIDAÇÃO DO ACERVO → Corrigir julgamento\`, botão **Validar candidato CNN 0,50 contra acervo completo (sem ativar)**. A inspeção XP já deve estar encerrada. Usa o checkpoint original pinado e o candidato exato \`reports/neural_online/recovery_candidates/faltando_v2_20261013T200814_846026Z_32cdaf.pt\` confirmado por SHA-256 \`9b94d40b46f9bd1b1930e5ee405244da43e7ad688a2fb473c492947b78271107\`, associado ao relatório de comparação \`comparacao_pesos_iluminacao_20261013T200852_765974Z_d7b0d1.json\` e à correção \`20261013T175115Z_ebf986ef\`.
- Preflight revalida a retificação humana dos 3 eventos/9 pares, relatórios de treinamento, checksum de ambos os checkpoints, inexistência de \`reports/neural_online/live_active.json\`, e impede qualquer candidato diferente. As duas avaliações usam **o mesmo inventário** de \`public/ok_archive\` e \`public/ng_archive\`; o inventário é reinspecionado para detectar mudança dos arquivos.
- Executor \`src/services/faltando_cnn_candidate_archive_validation.py\` usa \`interactive_training_validation.validate\` com \`FaltandoCNNLive.inspect\` — mesma inferência operacional, mas com \`checkpoint_path\` e \`expected_sha256\` explícitos e **sem KNN como substituto de predição**. A KNN é inspecionada separadamente só para consistência. O classificador usa limiares reais de revisão (\`0,10 < score < 0,90\`), distinguindo \`PASSOU\`, \`ERRO_CLASSIFICACAO\`, \`REVISAO\`, \`INVALIDO\`, \`FORA_ESCOPO\`. Nenhum backpropagation, escrita de memória, atualização de ponteiro ou comando 0/1.
- Saída final: \`reports/startup_regression/cnn_candidate_validation/comparacao_acervo_cnn_peso050_*.json\` com resumos, transições por imagem e por iluminação, contagem NG→OK/OK→NG, revisões e caminhos para dois relatórios individuais completos \`training_validation_*.json/.txt\`. Caso haja erro ou arquivo alterado, o comparativo final não é gravado.
- **Limite:** esta é a auditoria integral do acervo de ~221 PNGs e 211 imagens elegíveis na última execução (quantidades atuais apuradas na estação). Não afirmar holdout independente ou generalização: parte das imagens já esteve no treinamento. Para decisão futura, coletar NG/OK inéditos de peças independentes e revisar o efeito do gate de produção. Checkpoint ativo e política da linha permanecem intactos.
- Testes unitários simulados em \`tests/test_faltando_candidate_archive_validation.py\`, regressão Windows \`.github/workflows/faltando-cnn-recovery-tests.yml\`.

## 13/10/2026 — Etapa 3: experimento da perda por iluminação CNN FALTANDO V2

**Autorização:** após comparar 5/7 épocas sem sucesso no MID do evento FALTANDO 12:53, o operador autorizou avaliar **diferentes pesos da perda auxiliar SIDE/TOP/MID**, preservando o checkpoint original e sem promoção.

- **Motivo observado:** controle anterior de 7 épocas chegou a score NG `0.489674` em FALTANDO 12:53/MID (limiar `0.5`), com 8/9 das iluminações NG, 117/117 imagens históricas corretas e `promoted=false`. Fusão por maior logit NG dá gradiente principal principalmente à luz mais forte; perda auxiliar por luz `0.15` corrige classificações individuais, mas foi insuficiente no caso MID.
- **Experimentos novos:** três **treinos independentes, todos com 7 épocas**, pesos da perda auxiliar por iluminação `0.15` (controle), `0.50`, `1.00`. Cada rodada reinicia sementes e rede do checkpoint base íntegro original, usa os mesmos 67 eventos históricos + três NG corrigidos (SIDE/TOP/MID), e reforça os três novos eventos por época. A função `_supervised_loss` é aplicada igualmente no replay geral e na supervisão forçada. Treinos online comuns mantêm **exatamente** peso padrão `0.15`; pesos alternativos somente com `candidate_only=True` e a correção NG identificada.
- **Acesso:** na tela `TREINAMENTO • VALIDAÇÃO DO ACERVO → Corrigir julgamento`, escolher **Comparar CNN — perda por iluminação (0,15 / 0,50 / 1,00)**. Executar fora da inspeção XP; a janela inicia um único processo CPU e permite cancelar. A comparação antiga de 5/7 épocas permanece disponível e independente.
- **Segurança:** `validate_recovery_inputs` confere 9 pares e 3 eventos antes de cada rodada. SHA do checkpoint base e ausência de `live_active.json` são conferidos antes/depois de cada treino. Nenhuma rodada promove pesos, edita KNN, altera thresholds ou manda comandos 0/1 ao XP. Candidatos ficam em `reports/neural_online/recovery_candidates/`; relatórios individuais em `reports/neural_online/training_reports/`; comparativo em `reports/neural_online/recovery_comparisons/comparacao_pesos_iluminacao_*.json`, apenas após as três rodadas completas.
- **Métricas:** relatório consolida scores de SIDE/TOP/MID por evento, 9 NG corrigidos, 117 imagens históricas, falsos OK, gates, SHA-256 e caminho dos candidatos. `passed_internal_gates` não é autorização de produção nem prova de generalização. Mesmo um 9/9 treinado exige holdout por peça independente, validação de OK novos, observação em modo Sombra e aprovação posterior explícita.
- **Código/testes:** `src/scripts/train_faltando_cnn_v2_online.py`, `src/scripts/compare_faltando_recovery_light_weights.py`, `src/ui/archive_label_correction_ui.py`; `tests/test_faltando_light_weight_comparison.py` e `tests/test_faltando_live_incremental_learning.py`. Workflows Windows `faltando-cnn-recovery-tests.yml` e Linux `faltando-live-incremental-tests.yml`.

## 13/10/2026 — Comparação controlada: recuperação CNN com 5 e 7 épocas

- **Motivo:** primeiro experimento (3 épocas; arquivo `faltando_v2_20261013T183241_086586Z_e35ae5.json`) conservou 117/117 imagens históricas, passou de 4/9 para **8/9** NG corrigidos, mas o evento **12:53 FALTANDO/MID** ainda teve score NG **0,065607** e foi classificado OK. Gate `all_confirmed_online_correct=false`, `promoted=false`.
- **Autorizado:** duas rodadas de **5** e **7 épocas**, ambas reiniciadas do **MESMO checkpoint original verificado por SHA-256**; a segunda **NÃO** continua os pesos da primeira. A semente PyTorch, NumPy e Python é reinicializada por `train_online` em cada rodada. As 3 trincas NG corrigidas são supervisionadas a cada época, com replay completo do histórico e demais eventos online. A execução fica em modo manutenção, sem interface XP, sem acionar 0/1, sem promoção automática ou edição da memória KNN.
- **UI:** `TREINAMENTO • VALIDAÇÃO DO ACERVO → Corrigir julgamento → Comparar CNN FALTANDO V2 — 5 e 7 épocas`. Encerra o ODIN principal para abrir manutenção; pré-validação confere 3 eventos e 9 pares. Um único subprocesso CPU de manutenção executa cada rodada com nova instância de CNN e pesos originais; cancelamento encerra esse processo, sem deixar treinador filho independente.
- **Saídas locais, sem commit de pesos:** `reports/neural_online/recovery_candidates/` contém 2 checkpoints candidatos distintos; `reports/neural_online/training_reports/` contém 2 JSONs individuais; `reports/neural_online/recovery_comparisons/comparacao_5_7_*.json` contém métricas lado a lado para 5/7 épocas, 3 eventos, 9 iluminações e cada score NG, regressão histórica, gates, hashes e caminhos dos candidatos. O JSON só é concluído após as duas rodadas e verificação dos SHA-256; se uma rodar parcialmente, preservar os relatórios existentes para diagnóstico.
- **Garantias:** valida `candidate_only=true`, `promoted=false`, 3 `forced_events_per_epoch`, mesmo SHA do checkpoint base, scores SIDE/TOP/MID coerentes com acertos, integridade e isolamento dos arquivos de pesos, histórico e ponteiro ativo. Mesmo que um candidato acerte 9/9 no treino, **não é validação independente nem aprovação de produção**; o gate de implantação continuará exigindo holdout realmente inédito e autorização humana explícita.
- **Arquivos:** `src/scripts/compare_faltando_recovery_epochs.py`, `src/scripts/train_faltando_cnn_v2_online.py`, `src/ui/archive_label_correction_ui.py`, `tests/test_faltando_recovery_comparison.py`, workflow Windows `.github/workflows/faltando-cnn-recovery-tests.yml`.

## 13/10/2026 — Etapa 3: recuperação experimental CNN FALTANDO V2 após 9 retificações NG

- Evidência enviada: replay histórico completo em \`training_validation_20261013_180320_177528.json\`: KNN 221/221; CNN FALTANDO V2 205/211 imagens elegíveis, incluindo **5 NG classificados como OK** após a correção e 1 OK em revisão. Os 5 falsos OK estão entre 9 capturas retificadas (3 eventos); **MID erra 3/3**, SIDE 1/3, TOP 1/3; evento 12:53 FALTANDO erra 3/3. O operador confirmou que o componente faltante está claramente visível no **recorte de teste** exibido. Nenhum peso CNN foi alterado pela retificação.
- Auditoria estática: \`FaltandoCNNV2\`, \`train_faltando_cnn_v2_online.PairDataset\` e \`FaltandoCNNLive.inspect\` usam ordem \`SIDE, TOP, MID\`, máscaras independentes e as mesmas rotinas de letterbox RGB e foco central; não foi identificada troca explícita de luz. A documentação/inspeção estática **não prova** que todos os pares de bytes na estação correspondem, motivo do preflight por SHA/pixels.
- **Experimento offline sem promoção** integrado ao modo manutenção do botão \`Corrigir julgamento\`: \`Treinar CNN FALTANDO V2 — somente candidato\`. O preflight \`src/services/faltando_cnn_recovery_preflight.py\` exige transação \`COMPLETED\`, 9 JSONs de dataset NG, 3 journals online NG, cada um com SIDE/TOP/MID, \`event_id\` real, SHA-256 dos PNGs e igualdade visual dos pares de treinamento. Não usa nome/minuto como vínculo. Checkpoint pinado precisa ter hash original, e um \`live_active.json\` preexistente bloqueia a recuperação até auditoria dos pesos.
- O script \`train_faltando_cnn_v2_online.py\` aceita \`--candidate-only --recovery-correction-id <id>\`: replay histórico + online, com os 3 eventos retificados supervisionados **a cada época**. Avalia todos os eventos/luzes históricos e online, salva pesos em \`reports/neural_online/recovery_candidates/\`, e relatório JSON em \`reports/neural_online/training_reports/\`. Nesse modo **NÃO cria ou substitui \`live_active.json\`**, NÃO escreve resultado no journal \`outcomes\`, NÃO envia 0/1 ao XP nem ativa pesos automaticamente. Os resultados são testes internos em conjunto de treinamento/replay, NÃO garantem generalização; é necessária validação independente antes de considerar promoção.
- O botão \`Iniciar treinamento\` habitual continua sendo **somente replay**, não confundir com experimento de recuperação. O treino normal automático para novos exemplos segue suas regras anteriores, sem mudança de política. A recuperação requer ODIN sem recepção XP, no modo manutenção; permite cancelar, e bloqueia fechamento enquanto o processo treina.
- Testes \`tests/test_faltando_cnn_recovery_preflight.py\`, workflow Windows \`.github/workflows/faltando-cnn-recovery-tests.yml\`.

## 13/10/2026 — Retificação offline de 9 julgamentos humanos OK → NG (Etapa 2)

- Ferramenta nativa acessível em **TREINAMENTO • VALIDAÇÃO DO ACERVO → Corrigir julgamento**. Ao abrir, o ODIN encerra a operação normal e reinicia em **modo manutenção** (sem receptor XP, observador de arquivo, fusão nem painel de Produção). Em caso de bloqueio de inspeção/filas pendentes, a abertura é recusada.
- Seleção manual de **9 PNGs** em `public/ok_archive` e prévia **somente leitura**: para cada captura, exige igualdade visual pixel a pixel com exatamente um `*_source.png` do dataset, metadados `label=OK`, categoria/iluminação coerentes e `event_id` real. O conjunto deve formar **3 eventos completos SIDE/TOP/MID**, sem associação baseada em nomes ou proximidade de horários.
- Após digitar `CORRIGIR NG`, arquiva backups verificados por SHA-256 em `reports/label_corrections/<id>/before/`, move PNGs para `public/ng_archive`, move pares JSON/imagens de `public/dataset/nao_anomalia` para `public/dataset/anomalia` com `label=NG`, atualiza journals CNN vinculados ao `event_id`, substitui exclusivamente as identidades visuais afetadas na memória KNN persistente, registra proveniência de correção e verifica a leitura NG pós-gravação. Destinos preexistentes ou vínculos ambíguos bloqueiam a operação.
- Falhas tratáveis restauram as cópias originais automaticamente; transações interrompidas são bloqueadas até recuperação. Não altera checkpoints nem pesos da CNN (serão avaliados somente na Etapa 3). Ao concluir, fechar a janela de manutenção antes de iniciar o ODIN produtivo.
- A ferramenta depende de os registros `*_source.png` existirem e comprovarem o vínculo com os arquivos. Se o histórico local não satisfizer o contrato, **não forçar** nem manipular os JSONs manualmente; enviar o erro de prévia para diagnóstico.
- Código: `src/services/archive_label_correction.py`, `src/ui/archive_label_correction_ui.py`, `src/core/archive_persistent_memory.py`. Testes: `tests/test_archive_label_correction.py` e workflow `.github/workflows/archive-label-correction-tests.yml`.

## 13/10/2026 — Capturas originais XP nas imagens da inspeção

- Em ciclos multilight normais de rede, cada cartão SIDE/TOP/MID mostra a **captura original completa enviada pelo Windows XP**, sem recorte ou desenhos, seguida do **teste recortado pela AOI** e das **caixas maior e menor** já existentes.
- A origem de cada screenshot é o frame da **mesma iluminação e do mesmo evento**, sem reutilização como fallback entre luzes ou peças. Uma captura indisponível aparece como indisponível, nunca como cópia do teste.
- Exibição somente visual em Modo Teste e Produção: não modifica o julgamento, as ROIs dos especialistas, o fluxo de arquivos, o agente XP nem o caminho rápido sem pixmaps do Modo Sombra.
- Testes em `tests/test_adhesive_multilight_inspection.py` cobrem as doze imagens (quatro por iluminação), associação correta dos frames, ausência segura e limpeza no próximo ciclo.

## 21/10/2026 — Estratégia C: autorização de XP 0/1 em Produção supervisionada

**Armamento explícito:** após iniciar ODIN em **Modo Produção**, com nenhuma peça ativa, pressione **Ctrl+Shift+C** para **ARMAR** a estratégia C nesta sessão. Uma nova pressão desarma. Trocar de modo desarma. **Barra de espaço** pausa a automação existente e **desarma C imediatamente**; após retomar, rearmar manualmente *entre peças*. É proibido armar durante o julgamento de uma peça. A cada análise o armamento da sessão é registrado; nenhuma opção persiste automaticamente para a próxima sessão.

**Quando C pode enviar 0/OK ou 1/NG:** precisa de SIDE, TOP e MID analisadas integralmente, com o banco de memória C `READY`, proposta seletiva de **todas as três luzes**, concordância A/B em cada luz e mesmo rótulo C entre todas as luzes. As três decisões preexistentes CNN/especialistas devem concordar com a C e não podem ter pedido revisão **antes** de C. Não admite memória exata misturada, rótulo OCR como prova, voto faltante ou contradição física. A fusão deve confirmar resultado coerente; os vetos de checkpoint experimental, ausência física, NG corroborado e os outros da política de Produção continuam prioritários. A C somente valida propostas com o marcador `visionx.knn_c_supervised_candidate.v1` gerado pela fusão, nunca com flags isolados. Caso algum requisito não seja atendido, o XP aguarda **decisão humana 0/1** como antes.

**Envio:** somente a política `production_decision_policy` pode retornar `reason=knn_c_supervised_three_light_ok/ng` e autorizar. O controlador mostra **5 segundos de atraso antes do envio**, o dobro e meio do intervalo automático comum, permitindo espaço para pausar. Ele revalida decisão, identificação da peça e armamento imediatamente antes de executar a rotina produtiva `save_label("OK"/"NG", source="production_auto")`; essa rotina mantém o transporte XP e a persistência existentes. **A barra de espaço só impede comandos ainda não transmitidos; não desfaz um PRESS_0/PRESS_1 já enviado.**

**Qualificação:** este é um **piloto supervisionado autorizado pelo operador**, baseado na robustez sintética 805/805 sugestões corretas em 1.138 consultas artificiais, e NÃO em validação independente de produção. C só pode decidir automaticamente no subconjunto ainda menor de três luzes unânimes. A intervenção por espaço é um controle adicional, **não uma garantia contra defeitos NG mal classificados**. Acompanhar decisões reais e pausar se surgir divergência. Não alterar arquivos originais, KNN exata, CNN, XP protocolo ou memórias para implementar.

## 20/10/2026 — KNN estratégia C implantada para assistência às inspeções novas

**Evidência de seleção:** 569 originais OK/NG (sem considerar categoria da AOI), 2 variações leves por original, 1.138 consultas sem erros de execução. A seletiva C em 805/805 sugestões corretas (70,74% cobertura), 333 revisões, zero NG→OK entre suas sugestões; 97% de precisão condicional atingidos **apenas no acervo sintético**, não eventos independentes. A KNN A de classificação forçada errou 16 NG como OK e 39 OK como NG, a B errou 18 NG como OK e 31 OK como NG. O histórico prévio C com imagens originais teve 361/361 sugestões corretas. **Nenhuma destas medições autoriza emitir 0/1 automaticamente.**

**Integração runtime:**
- `main.py` instala `install_live_knn_strategy_c(MoEOrchestrator)` **depois** do roteador de memória exata. Pares `KNOWN_KNN`, conflitos de memória e replay com `_replay_without_memory` não passam por C.
- Em **NEW_CNN** e **NEW_EXPERTS**, prepara as assinaturas A e B em **thread de fundo** a partir do acervo OK/NG atual (sem categoria AOI), sem alterar nenhum arquivo e sem bloquear abertura do painel. Enquanto carrega ou se a memória falha, resultado anterior permanece intacto.
- Para imagens novas, A e B buscam cinco vizinhos da mesma iluminação e exigem concordância com os mesmos critérios conservadores usados no replay; C não altera pesos, nem a CNN, nem o especialista físico.
- Quando C emite sugestão, o julgamento atual mantém sua autoria e C é registrado em `analysis.detail.knn_c` e mostrado em `reason` como **SUGERE_OK** / **SUGERE_NG**. Mesmo havendo concordância, exige **confirmação humana** (`production_review_required`, `operator_review_required`, veto no trace) antes de qualquer XP. Quando C sinaliza NG contradizendo o OK original, muda a apresentação para **REVISÃO OBRIGATÓRIA**; quando sinaliza OK contradizendo NG, **não libera** um NG por hipótese.
- Se C se abstiver (`REVISAO`), nenhuma decisão existente muda. A rota exata reconhecida continua priorizada, inclusive com sua política original. Nenhuma sugestão C grava novas memórias como rótulo, cria dataset ou retreina o classificador.
- A fusão final **SIDE/TOP/MID** preserva todas as recomendações de C que requerem confirmação em `detail.knn_c_light_diagnostics`; mesmo que as três luzes sejam consolidadas como OK, um C NG em qualquer luz força **REVISÃO OBRIGATÓRIA** e o gate de produção bloqueia 0/OK. Para C OK versus NG, nunca libera o NG. Testes de fusão e política produtiva verificam isso.
- O resultado do replay **não prevê a precisão da C nas capturas reais**. A implantação atual é **assistida**, sem habilitar julgamento autônomo de peças novas. Só avaliar liberação 0/1 de C após rótulos reais novos confirmados por operador e revisão do gate industrial.

## 20/10/2026 — Correção do replay aumentado: gabarito e captura com resoluções distintas

O primeiro teste `knn_archive_augmented_20261020_184112_973702` executou 1.138 consultas, mas **968 foram INVALIDO** (`Par AOI inválido para variação de captura`), correspondendo a **484 PNGs** cujos pares de gabarito e captura possuem dimensões diferentes. O comparador original de assinaturas AOI já ajustava a captura à resolução do gabarito; apenas o gerador de variações exigia dimensões idênticas, indevidamente. A correção redimensiona **apenas a cópia da captura na RAM** para as dimensões do gabarito antes da perturbação, mantendo ambos sincronizados no jitter. Preserva molduras verdes e todos os PNGs originais. O TXT informa a contagem de capturas alinhadas. Foram adicionados testes de pares de dimensões diferentes, inclusive replay ponta a ponta completo. **Números do teste incompleto não permitem concluir a precisão das 1.138 consultas**; executar novamente após atualizar. Não altera categorias, limiares, treinamento nem produção.

## 20/10/2026 — Teste rápido de robustez: imagens levemente variadas, apenas OK/NG

**Objetivo:** testar se uma KNN visual construída temporariamente com os arquivos originais `public/ok_archive/*.png` e `public/ng_archive/*.png` reconhece **novas capturas parecidas** após pequenas mudanças de iluminação, sensor e enquadramento. **Não é treinamento da KNN de produção e não é teste de defeitos inéditos.**

```powershell
git pull origin central
python -m src.services.startup_regression.knn_archive_augmented_replay_cli --variations 2 --k 5
```

- Cada PNG OK/NG do inventário gera 2 consultas temporárias: **(1)** exposição ±1,5%, brilho ±3 níveis e ruído gaussiano s=1,25 apenas na captura; **(2)** deslocamento de ±1 pixel **idêntico** no gabarito e na captura, com desfoque leve apenas na captura. Molduras AOI verdes preservadas. Nenhum PNG gerado é gravado. **Não criar NG artificial** a partir de um OK movendo apenas o componente; isso mudaria a verdade física sem validação humana.
- As referências são **somente os outros PNGs originais**. A imagem de origem, seu hash e seu mesmo evento/prefixo são excluídos dos vizinhos, inclusive quando a consulta varia. Nenhuma variação é adicionada à referência para facilitar o teste. Categorias e nomes de defeitos AOI são **ignorados para decisão e vizinhos**; rótulo OK/NG é o da pasta original. A iluminação (SIDE/TOP/MID) é mantida para evitar confusão entre configurações distintas.
- Comparam-se KNN **A (visual)**, **B (visual + geometria)** e a seletiva **C (concordância)**; relatório por classe OK/NG, erros NG→OK, falsos NG, precisão condicional, revisões e cobertura, mais resultados separados para cada transformação. Resultados `reports/startup_regression/knn_archive_augmented_*.json/.txt`. Após 569 PNGs válidos, serão até 1.138 consultas simuladas e os **569 originais permanecem inalterados**.
- A detecção de caixa/epicentro nos PNGs é uma **reconstrução offline de contornos**, NÃO o mesmo estado nem as coordenadas registradas pelo julgador AOI durante a captura. Ausência da moldura menor nessa reconstrução **não significa** que a AOI não a detectou ou não julgou a peça. Não usar essa contagem como falha da AOI.
- **Limites e segurança:** algumas imagens OK/NG limítrofes podem não preservar o rótulo sob qualquer transformação; por isso as variações são pequenas e o resultado precisa de revisão humana antes de inferir segurança em eventos futuros. A KNN é de vizinhos (não uma rede neural), e **avaliar as consultas simuladas não treina nem melhora por si só a KNN de produção**. Replay não escreve memória, dataset, XP 0/1, CNN ou gates. O alvo >=97% continua sendo **precisão entre sugestões** com cobertura relatada separadamente e zero NG→OK no acervo, não acurácia 97% de todas as imagens.

## 20/10/2026 — Candidato C OFFLINE: concordância de A e B sem alterar a KNN de produção

A análise **pareada do relatório real `knn_archive_visual_20261020_171454_539491.json`** (569 imagens) mostrou: A visual v3 = 351/351 sugestões corretas, cobertura **61,69%** (218 revisões); B geométrica = 311/311 corretas, cobertura **54,66%** (258 revisões). Ambas tiveram zero NG→OK **entre sugestões**, mas os baselines gerais A/B mantiveram 13 NG→OK cada; B corrigiu 9 erros OK→NG e 1 NG→OK, introduziu 3 OK→NG e 1 novo NG→OK. **Não substituir A por B.**

A nova hipótese **C somente diagnóstica** é uma combinação *conservadora e determinística*: exige (1) votos completos da KNN A e da KNN B de acordo (OK/OK ou NG/NG); (2) **ao menos uma** sugestão seletiva A ou B nesse sentido; (3) nenhuma sugestão seletiva contrária. Caso contrário retorna `REVISAO` — inclusive se falhar extração ou faltar voto de B. C não consulta o rótulo esperado da imagem para sugerir; rótulos humanos entram apenas na auditoria final. O relatório apresenta `geometry_experiment.consensus_candidate` e `consensus_source_counts`, com subgrupos por categoria e iluminação; cada imagem contém `geometry_consensus_candidate`. A opção A/B do painel também mostra o resultado C. **Quando a geometria não está selecionada, A continua exatamente como antes.**

**Reaplicação retrospectiva à lista de 569 casos do relatório enviado (não é teste independente):** A e B emitiram 301 sugestões iguais, A emitiu outras 50 com B em revisão e B emitiu **10 sugestões adicionais** com A em revisão (8 OK e 2 NG), sem nenhum conflito entre sugestões; as 361 sugestões emitidas tinham votos A/B concordantes e eram corretas no acervo. Logo C teria **361/361 corretas, 208 revisões e 63,44% de cobertura** (+10 sugestões, +1,76 ponto percentual contra A). O próximo replay local reconfirmará a execução do código, mas os mesmos 569 rótulos **não podem validar generalização independente**. A precisão 100% entre sugestões no acervo e o marcador de meta condicional 97% **NÃO significam liberação automática nem segurança provada**, especialmente em `DESLOCADO`, `EMBORCADO` e `MUITOADESIVO`, cujos NG seguem sem sugestão automática de NG. Não há alteração de KNN exata, CNN, memória, XP 0/1, dataset ou roteadores produtivos. Esta implementação não baixa limiares, não inventa ROI, não usa datas e não cria treinamento com novos PNGs.

## 20/10/2026 — Experimento geométrico A/B: ampliar cobertura SEM trocar a KNN visual aprovada no replay

A KNN conservadora **v3 permanece o controle A** e continua exclusiva do acervo PNG OK/NG. Em `TREINAMENTO • VALIDAÇÃO DO ACERVO`, marcar **Comparar geometria de bordas (experimental, somente acervo)** e clicar **Testar KNN por similaridade** para executar, num mesmo subprocesso de baixa prioridade, um ranking alternativo **B**. A caixa começa desmarcada. CLI: `python -m src.services.startup_regression.knn_archive_visual_replay_cli --geometry-experiment --protocol visual_holdout --k 5`.

A assinatura geométrica compara o **gabarito à esquerda com a captura à direita**, removendo contornos de molduras verdes. Usa Canny para identificar **bordas do gabarito que desapareceram** e **bordas adicionais na captura** (tolerância de 1 px), preservando mapas 16×16, concentração e centros das bordas, cada um nas regiões **global**, **caixa maior** e **epicentro menor**, somente quando essas molduras foram realmente observadas. A similaridade experimental B é 65% do descritor visual A + 35% das diferenças geométricas. Os pesos são fixados como hipótese de engenharia, **não calibrados** no acervo. B usa o mesmo K=5, mesma categoria e iluminação, mesmas exclusões de cópia/mesmo evento e a mesma política conservadora (revisão em evidência insuficiente, meta condicional 97%, zero NG→OK observado no teste). Não usa datas.

Os relatórios `knn_archive_visual_*.json/.txt` incluem `geometry_experiment`, A e B, acertos por classe e categoria, sugestões corretas, cobertura, revisões, NG→OK e falhas da extração B. A saída do B tem `experimental_only=true` e `production_approved=false`. Falha na extração geométrica não invalida a pontuação A. **B não substitui A automaticamente mesmo que alcance >=97%**. Sem os PNGs reais na estação, não há novas métricas comparativas confiáveis: o JSON anterior contém vizinhos calculados pela assinatura A, que não basta para inferir B. Os 569 PNGs e seus rótulos são usados no replay; comparar no mesmo acervo não comprova reconhecimento de novas peças nem segurança do sistema físico. KNN de produção por memória exata, CNN, eventos, Fusion, XP 0/1, aprendizado online e memória permanecem inalterados.

## 20/10/2026 — KNN conservadora, meta 97% entre sugestões (não em 100% do acervo)

A KNN por similaridade continua somente como **candidato diagnóstico offline**, sem tocar em `VerifiedKNNMemory`, memória exata, CNN, decisão produtiva nem comandos XP `0/1`. Foi detectado um erro na política de 5 vizinhos: aceitar maioria simples de 3 NG contra 2 OK muito mais similares, mesmo quando o **voto ponderado da KNN favorecia OK**. Agora uma sugestão **NG exige simultaneamente maioria NG e voto ponderado NG superior a 0,5**; na divergência, a resposta obrigatória é **REVISAO**. A sugestão OK continua exigindo cinco vizinhos OK, similaridade experimental >=0,90 e pelo menos duas contraprovas NG independentes. Ambos os julgamentos continuam sendo hipóteses de pesquisa, nunca liberação física.

**Meta nova de 97%** significa `sugestões corretas / sugestões emitidas >= 0,97`; `cobertura = sugestões emitidas / todas as imagens` é medida separadamente. A auditoria `target_97pct_met` também exige execução completa e **zero NG sugerido como OK no replay**, sem alegar que haverá zero erro em peças futuras. O painel, CLI e relatórios JSON/TXT informam *precisão entre sugestões*, *cobertura*, *quantidade em revisão*, erros OK→NG e NG→OK, por categoria e iluminação. A meta da KNN baseline (98% por classe) continua independente. Qualquer cancelamento reprova a meta diagnóstica.

**Com base nos vizinhos JÁ registrados no arquivo `knn_archive_visual_20261020_144709_915599.json`:** a única sugestão errada era o OK `2026-10-07_1231_FALTANDO.png`, cujos vizinhos tinham maioria NG, mas voto NG ponderado de 0,2285. A regra corrigida o envia para revisão: 351 acertos entre 351 sugestões, 218 revisões, cobertura 351/569 = 61,69%. Esta é uma **reaplicação retrospectiva sobre o próprio acervo usado para identificar o erro**, não nova avaliação independente nem garantia de atingir 97% no futuro. Reexecutar `Testar KNN por similaridade` com os PNGs locais para verificar os resultados atuais.

## 20/10/2026 — KNN similaridade por VISUAL do par AOI (sem dias)

A KNN por similaridade continua **100% offline**, usando SOMENTE PNGs em `public/ok_archive` e `public/ng_archive`, sem executar nas inspeções e sem modificar a memória exata, CNN ou comandos XP. O protocolo único `visual_holdout` não utiliza data de captura: cada consulta é comparada com as outras imagens da mesma **categoria OCR** e da mesma **iluminação** (SIDE, TOP ou MID). Somente a própria imagem, cópias idênticas (hash SHA/pixels), o mesmo `event_id` comprovado e prefixos equivalentes ficam excluídos para impedir vazamento por auto-comparação. Outros exemplos, inclusive no mesmo dia, são elegíveis.

**Assinatura visual:** compara primeiro o **gabarito (lado esquerdo)** com a **captura/teste (lado direito)**. Detecta molduras verdes AOI sobre os recortes reais e cria mapas de diferença de cores LAB de três regiões: **imagem global (15%)**, **caixa maior (35%)** e **caixa interna/epicentro menor (50%)**. A última só existe quando duas molduras aninhadas forem realmente detectadas. As próprias linhas verdes são removidas da medida de diferença, para não confundir uma marca da AOI com falta de componente ou deslocamento. Se faltarem molduras, compara somente as escalas disponíveis, registra a ausência e **não inventa** um epicentro. As assinaturas são calculadas apenas para replay experimental; a KNN de produção mantém sua representação e regras.

A política seletiva ainda retorna hipóteses **SUGERE_OK, SUGERE_NG ou REVISAO** e utiliza cinco vizinhos visuais distintos, limiar inicial *experimental* de similaridade `0.90` no novo descritor e exemplos OK/NG de contraprova por identidade de pixel, não por dias. O limiar NÃO é probabilidade ou validação. O rótulo da pasta da imagem consultada não entra na decisão; serve apenas para conferir acerto no final. O relatório JSON/TXT mostra acerto OK e NG por categoria, iluminação, regiões AOI encontradas e casos sem cobertura; permanece separado do replay de memória exata. CLI: `python -m src.services.startup_regression.knn_archive_visual_replay_cli --protocol visual_holdout --k 5`. Sem imagens PNG do acervo na estação, não se deve afirmar novos percentuais.

**Limitação:** pares muito parecidos no mesmo lote podem estar correlacionados, mesmo não sendo duplicatas idênticas. O replay visual não comprova desempenho em peças fisicamente independentes. Sem comando de julgamento físico, sem atualização do modelo de produção.

## 20/10/2026 — Segundo teste KNN: reconhecimento por similaridade (offline)

Na seção **TREINAMENTO • VALIDAÇÃO DO ACERVO**, o botão **Testar KNN por similaridade** executa `src.services.startup_regression.knn_visual_panel_worker` em subprocesso com prioridade baixa, separado do botão **Iniciar treinamento** (memória exata/CNN). O botão **Corrigir julgamento** foi retirado da janela principal; a rotina administrativa de manutenção preserva sua implementação, mas não é mais acessível por esse painel.

O novo teste percorre TODOS os PNGs de `public/ok_archive` e `public/ng_archive`, extrai o par gabarito/teste e a categoria pelo contrato OCR atual (`info["category"]`), calcula a diferença visual em três escalas (global/caixa maior/epicentro menor) e busca até cinco vizinhos visuais **independentemente da data**, na mesma categoria e iluminação. Nunca permite que a consulta seja seu próprio vizinho, nem cópias com SHA/pixels iguais ou capturas de mesmo evento/prefixo. Apura acertos **OK e NG separadamente**, NG→OK perigoso, OK→NG, sem cobertura e inválidos; detalha SIDE, TOP e MID, além de conjuntos estimados somente SIDE ou SIDE/TOP/MID. Quando não há manifesto válido, a quantidade de luzes no mesmo prefixo é **somente um agrupamento diagnóstico**, não prova identidade física de um evento ou consenso multilight.

O teste é **read-only**: não escreve memória KNN, datasets ou checkpoints, não altera a CNN, não comanda XP/0/1 e **não promove predição aproximada a KNOW/OK automático em Modo Produção**. Não é retreinamento: avalia experimentalmente a assinatura visual em PNGs diferentes do acervo. Um resultado bom não comprova generalização a novas placas/lotes, especialmente se não houver NG suficientes e sessões independentes. Relatórios completos em `reports/startup_regression/knn_archive_visual_*.json` e `.txt`, com progresso/cancelamento pelo painel. CLI opcional: `python -m src.services.startup_regression.knn_archive_visual_replay_cli --protocol visual_holdout --k 5`.

## Botão Treinamento: validação visual do histórico CNN FALTANDO V2 + KNN

Na janela principal do ODIN, em **Teste, Produção ou Sombra**, a seção `TREINAMENTO • VALIDAÇÃO DO ACERVO` oferece `Iniciar treinamento`, uma barra de progresso por imagem/motor, `Cancelar` e resultados visuais: acertos OK e NG de cada motor, taxas, regressões, revisões, casos sem cobertura, inválidos e imagens fora do escopo CNN. Ao final, os relatórios completos são salvos em `reports/startup_regression/training_validation_*.json` e `.txt`, com caminhos exibidos no painel.

Apesar do nome do botão, trata-se de **validação somente leitura**, NÃO de novo treinamento de pesos ou inclusão de rótulos. A KNN usa a memória persistente existente para todos os PNGs OK/NG, incluindo adesivo; a CNN FALTANDO V2 executa o checkpoint atual em FALTANDO, EMBORCADO, INVERTIDO e DESLOCADO, sinalizando MUITO ADESIVO como fora do escopo, nunca como acerto. Revisa um arquivo por vez; a avaliação é executada por processo separado de baixa prioridade, mantendo o uso normal do ODIN. Cancelar interrompe cooperativamente e salva relatório parcial quando possível; se OCR/inferência travar, o processo pode ser forçado a parar sem gerar parcial. Os arquivos de origem e o motor de produção não são modificados. Não confundir replay histórico com precisão em imagens inéditas.

Atualizar e abrir normalmente:

    cd "C:\visionx-neural-main"
    git pull origin central
    python main.py

Documentação em `docs/ODIN_STARTUP_REGRESSION_GATE.md`.

---
## Aprendizado ao vivo na mesma sessão — KNN + CNN FALTANDO V2

Após confirmação humana 0/OK ou 1/NG, inclusive pelo teclado XP no Modo Sombra, a memória KNN grava **o par AOI imediatamente antes de avançar a peça**, não apenas quando uma imagem for arquivada. Uma nova captura com o mesmo gabarito/teste pixel-a-pixel, categoria e iluminação recupera o rótulo confirmado sem esperar worker. Isso funciona em Modo Teste, Sombra e intervenção humana na Produção, mesmo que o arquivamento visual esteja desativado. A identidade gravada é permanente em `data/knn_archive_memory/memory.json` e independe dos PNGs originais.

A CNN FALTANDO V2 também consulta essa experiência exata para casos confirmados, enquanto os pesos aprendem de maneira incremental e assíncrona. O journal `reports/neural_online/events/` conserva pares gabarito/teste e rótulos humanos de novos casos `NEW_CNN` de FALTANDO, EMBORCADO, INVERTIDO e DESLOCADO, com 1–3 luzes reais do mesmo evento. Os checkpoints só são promovidos após gates de regressão. Cache efêmero da CNN evita refazer inferência de pares idênticos na mesma sessão, mas **não transforma uma decisão automática em rótulo supervisionado**.

Após excluir fotos dos arquivos OK/NG, o snapshot KNN e os checkpoints CNN continuam. Faça backup externo de `data/knn_archive_memory/`, `reports/neural_online/` e `reports/faltando_neural/` antes de limpar/reinstalar a estação. A memória de correspondência exata não equivale a generalização para imagens diferentes. Regras de decisão de produção e segurança do XP não foram alteradas. Instruções e limitações em `docs/ODIN_STARTUP_REGRESSION_GATE.md`.

---
## Sincronização automática KNN entre Modo Teste, Produção e Sombra

**19/10/2026 — Correção do contrato OCR do acervo:** o `ScreenMonitor` reconhece a categoria em `info["category"]` e deixa `info["value"]` vazio. O importador automático KNN, a importação manual e o replay do botão Treinamento liam incorretamente apenas `value`, causando falsos `UNKNOWN` mesmo com categoria correta. Os três agora usam a categoria efetiva do OCR; a leitura de `value` fica apenas como compatibilidade com capturas antigas. Categoria realmente ausente ou divergente continua rejeitada, sem inferência pelo nome do arquivo nem alteração do rótulo OK/NG. O cache antigo `archive_rejections_v1.json` é ignorado automaticamente para permitir reaprender essas fotos sem modificar o PNG. Novas rejeições reais ficam em `data/knn_archive_memory/archive_rejections_v2.json` e em `KNNArchiveAutoMemory.status()["pending_or_failed"]`; o terminal mantém avisos resumidos. Para forçar nova extração após futura mudança do OCR, feche o ODIN e exclua **somente** `archive_rejections_v2.json`, nunca `memory.json` ou toda a pasta. Erros temporários de I/O/PNG continuam em retentativa. Nenhum comando XP ou veredito de Produção foi alterado.

Um observador de pastas iniciado automaticamente em `main.py` monitora `public/ok_archive/` e `public/ng_archive/`. Cada PNG novo corretamente gravado é validado, convertido em assinatura AOI e adicionado à memória KNN permanente em `data/knn_archive_memory/memory.json`, sem interação e sem executar sincronização manual. A persistência ocorre em worker separado da análise rápida. As filas de arquivamento avisam quando um arquivo foi salvo; cópias externas também são detectadas. Após reiniciar, o sistema recupera os PNGs ainda não importados; os dados já importados sobrevivem à exclusão das imagens de origem.

A pasta define o rótulo OK/NG do exemplo importado; as predições não ganham validação independente por isso. Corrupções, conflitos de rótulo e arquivos não processáveis não recebem OK automático. Essa função **não exige arquivar todos os eventos** e não altera as configurações de captura/arquivamento de cada modo. Para garantia contra perda de disco, manter backup externo de `data/knn_archive_memory` e conferir importações pendentes antes de excluir PNGs. Mais detalhes e testes em `docs/ODIN_STARTUP_REGRESSION_GATE.md`.

---
## Memória KNN permanente dos arquivos OK/NG — 13/10/2026

O ODIN agora dispõe de memória KNN histórica durável, independente dos PNGs depois de uma sincronização bem-sucedida. A importação aprende OK e NG a partir de public/ok_archive e public/ng_archive, grava identidades do par gabarito/teste e assinaturas visuais em data/knn_archive_memory/memory.json, reabre o arquivo salvo e testa a recuperação dos mesmos casos. A recuperação do acervo memorizado é distinta da validação de generalização KNN (>=98% por classe).

PowerShell (primeira importação e novas imagens):

    cd "C:\visionx-neural-main"
    git pull origin central
    python -m src.services.startup_regression.knn_archive_memory_cli

Verificar memória já salva sem ler fotos:

    python -m src.services.startup_regression.knn_archive_memory_cli --status

Relatórios: reports/startup_regression/knn_archive_memory_*.json e *.txt. Os registros memorizados persistem após exclusão dos PNGs. Nunca excluir imagens antes de verificar que foram importadas. Memória local não é enviada pelo GitHub: faça backup externo de data/knn_archive_memory. **Novos PNGs agora são importados automaticamente** ao entrar em `ok_archive` ou `ng_archive`, em qualquer modo, por observador em background iniciado em `main.py`. Importação é assíncrona e erros de arquivo/OCR são retentados; excluir PNG antes da importação impede retenção. A sincronização manual permanece opcional para auditorias completas. O roteador de produção passa a reconhecer pares exatos dessa memória mesmo sem fotos originais; qualquer conflito de rótulo impede decisão automática OK. Mais detalhes em docs/ODIN_STARTUP_REGRESSION_GATE.md.

---
## 14/10/2026 — OCR por subprocesso e intervalos de estabilização XP

Após o pré-aquecimento, o gargalo seguinte migrou para a etapa OCR da primeira iluminação SIDE (de 703 ms a 1.841 ms em capturas distintas). A instrumentação `src/services/aoi_ocr_timing.py` mede, por evento, as chamadas reais ao Tesseract: leitura da região azul, eventual tentativa da região vermelha, localização de campo `Parts`, leitura alfanumérica e leitura numérica. O relatório de ciclo informa **quantas chamadas executaram**, tempos separados, falhas e o motivo para pular/repetir a releitura. O OCR multilight continua reutilizado nas luzes TOP/MID apenas para a mesma peça, sem reutilizar tempos da peça anterior. Somente metadados de desempenho são retidos no perfil; textos reconhecidos/imagens não são duplicados nele.

Os transportes de imagem XP também registram quantidade de frames confirmados, intervalo do último par estável, janela configurada de assentamento TOP/MID e quantos frames foram recebidos **antes** de terminar essa janela. Isso permite comparar o tempo de transporte, intervalo entre capturas e estabilização, sem relaxar o contrato de **duas imagens consecutivas** nem modificar comandos do XP.

**Importante:** este PR é intencionalmente diagnóstico. Não suprime releituras OCR ambíguas antes de comparar seus resultados com o acervo, pois fazê-lo pode transformar `RI~5` em peça errada (`R3~5`, por exemplo). Não altera `Board`, `Parts`, `Value`, categoria, roteamento, pesos, SHA, limiares ou decisões 0/1. Use um novo relatório após atualização para decidir a otimização OCR efetivamente segura.

## 14/10/2026 — Preparação antecipada não bloqueante do índice KNN e da CNN

Após criar e exibir a janela ODIN, `src/services/inspection_warmup.py` inicia dois workers Python daemon (não Qt) independentes: o primeiro reconstrói o índice de pares humanos **exatos** em `VerifiedKNNMemory`; o segundo valida SHA-256/metadados e carrega o checkpoint de `FaltandoCNNLive` em RAM. Nenhuma classificação é antecipada e nenhum comando é enviado ao Windows XP. A primeira peça continua usando **a mesma inspeção síncrona e fail-closed**, inclusive se chegar antes de os workers terminarem; locks impedem que o índice ou o modelo sejam usados parcialmente.

O índice permanece verificado pelo snapshot do especialista em cada lookup e é invalidado em `reload_memory`; mudanças de checkpoint/pointer ou falha de hash invalidam a preparação neural e seguem em **REVISÃO OBRIGATÓRIA**. O Debug XP por iluminação exibe `KNN warmup estado/duração` e `CNN warmup estado/duração` além dos tempos reais do ciclo. A duração do aquecimento mede trabalho realizado em background, **não representa ganho garantido**, sobretudo se chegar uma peça antes do término. Tests cobrem concorrência, equivalência da CNN e invalidação da memória e checkpoint. Não alterar timers XP, regras 0/1, arquitetura, pesos ou limiares.

## 14/10/2026 — Remover importações de treino da inspeção e medir o índice KNN

Na primeira inspeção real, a CPU PyTorch executou SIDE em ~106 ms, TOP em ~13 ms e MID em ~18 ms, mas a primeira consulta do ponteiro do modelo consumiu ~5,09 s. A rota FALTANDO v2 agora consulta o schema de ponteiro num módulo **leve** (`src/core/neural/faltando_checkpoint_contract.py`) em vez de importar `train_faltando_cnn_v2_online.py`, que aciona o stack de treinamento. O preprocessamento de gabarito/teste em duas escalas foi movido **sem alteração de pixels ou tensores** para `src/core/neural/faltando_preprocessing.py` e é importado tanto pelo treino quanto pela CNN live. Checkpoint, SHA-256, regras de validação, scores, limiares, KNN e decisão 0/1 não foram alterados. Parte do tempo inicial pode permanecer por depender da inicialização legítima de PyTorch: isso exige uma medição na estação, não uma estimativa.

Também foi incluída telemetria do **primeiro roteador de memória verificada** no Debug Técnico por iluminação, antes da chamada à CNN: custo do snapshot persistente, hashes, cópia da lista de assinaturas, reconstrução/consulta de índice e marcador `index_reused`. O índice já existia em RAM e continua reaproveitado enquanto a identidade da memória não mudar; reload o invalida. Integridade violada e conflito continuam levando a revisão, sem atalhos por similaridade. A instrumentação funciona inclusive para KNOWN/CONFLICT/UNAVAILABLE e não reusa medições de uma peça anterior. Comparar o novo perfil SIDE e os tempos de inicialização com os 15,37 s deste relatório antes de decidir a próxima otimização.

## 14/10/2026 — Diagnóstico interno CNN FALTANDO v2 (etapa 1)

O Debug Técnico multilight apresenta, separadamente para SIDE/TOP/MID, o custo da consulta à memória persistente, o tempo total da rota neural e o perfil interno `visionx.faltando_cnn_v2_performance.v1`: verificação do ponteiro/checkpoint, cálculo dos hashes do par, consulta do cache, obtenção do modelo, SHA-256 de integridade do checkpoint, desserialização do PyTorch, construção/carregamento do modelo, preparação dos tensores e **forward efetivo da CNN**. Também mostra `torch_num_threads`, `torch_num_interop_threads`, `cache_hit` e `checkpoint_loaded`.

O novo bloco está em **Copiar debug**, após a análise local da respectiva iluminação. A cópia dos scores e veredictos continua inalterada. Tempos do modelo carregado não podem ser somados ao seu detalhamento; o cache retorna um **perfil novo**, sem reaproveitar o tempo da primeira consulta. Falhas de integridade continuam em REVISÃO OBRIGATÓRIA. Nesta etapa **nenhuma otimização da CPU, threads, rede, pesos, limiares ou gates de produção foi aplicada**. Executar novamente na estação e comparar as três fases para decidir qual implementação merece otimização e testes de equivalência.

## 14/10/2026 — Perfil temporal no Copiar debug técnico XP

A cópia de debug da captura de rede inclui agora **PERFIL DE TEMPO POR ETAPA (ms)** e os maiores tempos observados no mesmo event_id da peça. O perfil separa intervalo entre a liberação do gate e a próxima SIDE estável, transferência TCP, descompressão, espera de estabilidade, fila Qt, validação de entrada, barras/recortes, OCR SIDE (ou reutilização de metadados nas outras luzes), geometria, inferência, renderização, comando→imagem TOP/MID, fusão SIDE→resultado e apresentação/espera posterior do Modo Produção. O tempo anterior ao primeiro pacote SIDE e a execução interna do Windows XP não são mensuráveis neste relatório, por isso não são inventados. Medições são monotônicas, passivas, isoladas por evento e **não aditivas** onde há sobreposição. O arquivo de pesos e o agente do XP não foram alterados. Após integração, copiar debug de uma peça lenta em Teste, Sombra e Produção para localizar o maior trecho; só então decidir uma otimização adicional.

## 14/10/2026 — Sobreposição da aquisição TOP/MID nos três modos

A automação agora solicita MID assim que TOP estável é extraída e armazenada, sobrepondo a coleta MID ao cálculo de TOP em Teste, Sombra e Produção. A validação de dois frames estáveis por luz, a janela de 0,35 s, o timeout de 8 s e a fusão obrigatória SIDE/TOP/MID não mudaram. Nenhum comando 0/1 é antecipado: a Produção continua com os gates e a apresentação existentes. O painel registra uma única mensagem por mudança de estado do ACK do modo rápido XP, distinguindo o intervalo confirmado de 0,18 s da situação em que o agente antigo pode continuar com 3 s. A melhora exata requer medição real com o agente XP instalado; o GitHub não atualiza o Windows XP automaticamente.

## 13/10/2026 — Aquisição XP rápida em Sombra, Teste e Produção

Os três modos solicitam o intervalo de envio de imagens de 0,18 s do agente XP (se houver ACK, com lease de 25 s). OCR realizado na SIDE é reutilizado apenas em TOP/MID da mesma peça. TOP/MID exigem janela de estabilização de 0,35 s após o comando e dois frames consecutivos estáveis antes de serem processados; o julgamento final permanece baseado em SIDE/TOP/MID. Teste e Produção preservam imagens, especialistas, debug e regras atuais. Em Produção, a apresentação/scroll, a pausa por Space e a espera antes de 0/1 automático **não são reduzidas**, por segurança. Nenhuma regra CNN/KNN mudou. Atualização do agente XP exige instalação manual, e os 2–3 s de latência ainda precisam de medição na linha.

## Meta KNN e autonomia de produção — 13/10/2026

A memória **KNN** tem uma nova meta própria: **>=98% de OK→OK nos PNGs
de `public/ok_archive/` e >=98% de NG→NG nos PNGs de
`public/ng_archive/`**, usando só essas duas pastas como
fonte de dados e verdade esperada. Contar cada PNG, inclusive ADESIVO,
e contar erros, revisões e casos sem cobertura como não acertos.
Não incluir os 952 registros legados nem aproveitar acertos CNN para
elevar a nota KNN. Separar recuperação por memória exata da avaliação
KNN sem consultar a própria imagem como vizinho.

A versão final do ODIN **não dependerá de um operador** para cada
decisão. O bloqueio permanente por `REVISÃO OBRIGATÓRIA` deve ser
substituído por um caminho automático **seguro e comprovado** de
tratamento de incerteza e segregação/rejeição da peça, nunca liberando
OK por falta de evidência. **São requisitos futuros ainda não
implementados nesta atualização documental.** A meta anterior
CNN 100% no seu escopo continua separada.

Referência: [requisitos detalhados](docs/ODIN_STARTUP_REGRESSION_GATE.md)
e [histórico de arquitetura](estrutura_projeto.md).

---

## Diretriz atual — 13/10/2026: meta CNN 100% do acervo e ODIN sem operador

A prioridade do projeto passou de >=98% para **100% de concordância
operacional OK/NG** nas imagens efetivamente arquivadas em
`public/ok_archive/` e `public/ng_archive/`, usando a **CNN sem KNN**;
outras auditorias e JSONs legados não entram nessa aprovação. 
A exceção previamente definida é **MUITO ADESIVO**, preservado e
adiado para CNN especializada; não conta como sucesso nem como
imagem elegível da CNN compartilhada.

No replay real mais recente (09/10/2026), a CNN obteve **202/202
predições binárias históricas corretas**, porém **201/202 decisões
operacionais conclusivas**, por uma revisão no caso
`2026-10-09_0857_DESLOCADO_SIDE.png`. Portanto, a nova meta de
100% operacional ainda está pendente. A CNN não foi retreinada.

O ODIN final **não terá um humano julgando inspeções**, logo o
`REVISÃO OBRIGATÓRIA` bloqueante não é aceitável como comportamento
final em produção. Casos inconclusivos exigem um caminho autônomo
**seguro de rejeição/segregação**, não transformação silenciosa em OK.
A política atual e os comandos 0/1 permanecem intactos até que essa
solução seja implementada e validada no equipamento. 100% no histórico
não garante confiabilidade de novas imagens, especialmente sem NG real
DESLOCADO. Ver plano e critérios em
[`docs/ODIN_STARTUP_REGRESSION_GATE.md`](docs/ODIN_STARTUP_REGRESSION_GATE.md).

---
## 09/10/2026 — Ajuste de escopo CNN e duas falhas falsas confirmadas pelo operador

**Decisão humana:** MUITO ADESIVO permanece no arquivo, mas fica **fora do
denominador da meta de 98% da CNN atual**. Uma CNN própria para adesivo
será considerada no futuro, quando houver dados OK/NG suficientes.
Não apagar PNGs, não substituir a inspeção adesivo existente, não treinar
CNN de adesivo agora. Os relatórios preservam também o placar do
**acervo inteiro**, para não confundir exclusão com sucesso.

**Replay real 09/10, antes desta alteração:** 212 PNGs, 202 do escopo
CNN FALTANDO V2; 200/202 decisões conclusivas corretas (99,01%), com
15/15 NG reconhecidos e 0 NG classificados OK. Os outros 10 são adesivo
(8 OK e 2 NG), sem CNN. Zero manifestos explícitos multilight.

**Duas imagens OK confirmadas pelo operador:**
- `2026-10-02_1542_FALTANDO.png`: OCR identificou categoria FALTANDO,
  mas faltou ao menos um campo de identidade. **Replay somente leitura**
  agora registra quais campos `board/parts/value` estão ausentes e
  **executa a CNN se o OCR da categoria coincidir**. O replay não usa
  identidade para decidir visualmente; a proteção operacional de
  identificação, KNN/XP e produção permanece inalterada. Resultado
  CNN efetivo só será conhecido com nova execução na estação.
- `2026-10-09_0857_DESLOCADO_SIDE.png`: OK confirmado; score CNN NG
  `0.10031582415103912` e predição binária OK, mas decisão operacional
  foi **REVISÃO OBRIGATÓRIA** porque o corte conservador para OK é 0,10.
  **Não forçar FALHA FALSA nem modificar limiar com base em um único OK**:
  não há NG DESLOCADO real disponível para validar segurança. A confirmação
  humana do rótulo não altera o veredito obtido da CNN nem o histórico.
  O desenvolvimento especializado DESLOCADO continua arquivado.

Novos indicadores: `requested_cnn_scope.target_met` (meta das
categorias cobertas), `overall.requested_cnn_scope_98pct_target_met`,
e `overall.historical_98pct_target_met` (meta de TODO arquivo,
incluindo categorias sem CNN; permanece separado). Revisões e casos
inválidos na CNN continuam falhas. Nenhum checkpoint, treinamento,
limiar produtivo ou gate foi modificado. Validar novamente na estação.

---

## 09/10/2026 — Meta principal de regressão CNN em todo o histórico visual (98%)

**Critério do operador:** todas as imagens históricas com rótulo OK/NG
devem passar novamente pelas **CNNs**, usando o próprio PNG:
- OK original continua OK; NG original continua NG;
- tolerância inicial de 1–2% de discordância, isto é, >=98% de
  concordância histórica **sobre o acervo inteiro**, não somente
  exemplos fáceis;
- revisar erros individuais, com resultados separados por
  categoria, iluminação e principalmente NG; revisão obrigatória
  NÃO é classificada como um acerto;
- a KNN NÃO substitui o resultado CNN, nem converte erro em sucesso.

**Limitação física do acervo, comprovada pelos diagnósticos anteriores:**
`public/ok_archive` / `ng_archive` tinham 212 PNGs na última
varredura; os 952 JSONs de memória incluem 815 registros legados v2
sem par de imagens. **Uma CNN não pode reexecutar 815 inspeções
visuais a partir de assinaturas vetoriais não invertíveis.** Para
análise CNN desses casos, recuperar novas capturas verdadeiras.
Não inventar pixels nem declarar 952/952 com KNN.

**O que já existe:** `FaltandoCNNLive` usa checkpoint FALTANDO V2
para FALTANDO, EMBORCADO, INVERTIDO e DESLOCADO (escopo efetivo
da CNN compartilhada). Resultado anterior de 201/202 para esse
escopo (~99,50%) supera a tolerância de 98%, mas precisa ser
reconfirmado na estação e inclui uma revisão SIDE.
A categoria MUITO ADESIVO ainda usa motor físico especializado
e **não possui CNN treinada pronta**. Na última contagem havia
10 PNGs de adesivo: sem CNN, 98% do total de 212 não pode
ser comprovado. Não treinar uma CNN adesivo com poucos exemplos
sem holdout NG/OK apropriado; primeiro qualificar dados.

**Implementação somente leitura:**
- `src/services/startup_regression/cnn_full_history_replay.py`
  reanalisa **todos** os PNGs do inventário validado, obtém
  gabarito/teste pelo extrator AOI real, verifica categoria pelo
  OCR e avalia CNN FALTANDO V2 **sem chamada KNN**. Checkpoints
  precisam passar verificação SHA-256 e metadados.
- Para cada PNG registra esperado, categoria, iluminação,
  hash, CNN, score NG bruto não calibrado, predição binária
  informativa, veredito operacional, revisão/erro, checkpoint.
  `PASSOU` exige decisão operacional OK/NG correspondente;
  revisão, OCR inválido, arquivo corrompido, categoria sem CNN
  ou checkpoint ausente NÃO passam.
- Métricas por categoria, iluminação e rótulo: OK→OK, OK→NG,
  OK→revisão, NG→NG, NG→OK, NG→revisão. Também separa
  acerto binário do score bruto de aprovação operacional.
- Eventos TOP/MID/SIDE só são agregados com manifesto
  de três imagens explicitamente vinculado. Não inventar
  evento a partir de nomes semelhantes ou minutos próximos.
  O replay percorre **todos** os `manifest_links` de cada PNG:
  um arquivo compartilhado por dois eventos não apaga a auditoria
  de nenhum deles. Se o papel SIDE/TOP/MID do manifesto não coincide
  com a iluminação realmente inferida pela CNN, o evento falha
  em vez de fingir que houve três inferências válidas.
  Manifestos inválidos e identificadores de evento duplicados
  impedem a aprovação histórica.
- Além dos >=98% gerais, **OK e NG separadamente** precisam
  alcançar >=98% entre seus respectivos PNGs (quando a classe
  existe no acervo). Isso impede que predominância de OK esconda
  NG classificados como OK ou enviados à revisão.
- O TXT apresenta resultados por modelo, classe, categoria e
  iluminação, além dos eventos explícitos reprovados.
- Retenção total é acertos / **total de PNGs**, inclusive
  categorias sem CNN. `historical_98pct_target_met` exige
  >=98% do arquivo todo e **cobertura completa por CNN**.
  Mesmo se atingido, o relatório declara
  `production_approved=false`: reexecutar imagens usadas
  no treino não mede desempenho em defeitos inéditos.
- `cnn_full_history_replay_cli.py`: gera
  `reports/startup_regression/cnn_full_history_*.json`
  e TXT, sem gravar dataset, pesos, decisões XP ou ativar gate.
- `tests/test_cnn_full_history_replay.py` e o workflow
  `startup-regression-cnns.yml` validam os contratos.

```powershell
cd "C:\visionx-neural-main"
git pull origin central
python -m src.services.startup_regression.cnn_full_history_replay_cli
```

**Próximos passos:** analisar o novo relatório real da estação.
Se categoria CNN coberta cair abaixo de 98%, identificar casos,
checar dados/rótulos e treinar candidato CNN com conjunto
independente sem substituir checkpoint atual. Em adesivo,
primeiro qualificar quantidade e variedade de OK e NG para
justificar CNN especializada. Sem KNN e sem lançamento
operacional só pelo indicador histórico.

---

## 09/10/2026 — Avaliação seletiva KNN com teste por dia separado (somente leitura)

**Ponto de partida real:** auditoria com 952 registros (891 OK e 61 NG).
O baseline KNN Top 5 classificou 26 NG como OK; a política experimental
balanceada com revisão deixou 2 NG incorretamente liberados como OK, porém
gerou 248 revisões e só 23 NG detectados automaticamente. Essa diferença
veio sobretudo de abstenções, **não** de uma classificação NG de 100%.
Os dois NG restantes eram de FALTANDO:
`memory_NG_20260804_082605_918.json` e
`memory_NG_20261007_123710_374.json`.
Não subir limiares usando esses mesmos registros para anunciar 100%.

**Código autorizado (somente diagnóstico):**

- `src/services/startup_regression/knn_selective_holdout.py`: separa
  a avaliação em três conjuntos por **dia completo inferido do nome JSON**:
  `memory_train`, `calibration`, `heldout_test`. Datas inteiras não
  atravessam as partições; eventos declarados e assinaturas idênticas
  encontradas em mais de uma partição são retirados da validação.
- A distribuição por data é determinística e estratificada por dias
  com NG para tentar oferecer NG em todos os três grupos. **Não é
  necessariamente cronológica**; sem ID físico da placa/lote,
  independência real ainda NÃO está comprovada. Não chamar
  `heldout_test` de validação em placas inéditas.
- A assinatura da consulta é comparada somente contra os vetores
  guardados em `memory_train`, usando
  `compare_anomaly_signatures` e voto KNN existente de referência.
  O rótulo humano da consulta serve apenas para métricas APÓS a
  decisão, não para alterar a inferência. Ausência de vizinhos
  de uma das classes vira `REVISAO_OBRIGATORIA`.
- A calibração examina um **grid fixo antes do teste** de tetos
  de voto NG para liberar OK (0, .10, .20, .25, .30, .35, .40)
  e semelhança mínima (.80, .85, .90, .95). Uma política só é
  candidata se não liberar nenhum NG como OK NA CALIBRAÇÃO
  e mantiver pelo menos 20% dos OK automáticos na calibração.
  Dentre as elegíveis, seleciona maior liberação OK e
  congela os parâmetros antes do teste.
- Se não houver ≥3 dias com NG, se faltarem classes em alguma
  partição ou se nenhuma política calibrada for útil, o
  diagnóstico relata BLOCKED e não finge aprovação.
- Mede **separadamente** resultado no teste reservado:
  NG liberados como OK, NG classificados NG, NG revisados,
  OK classificados OK, OK classificados NG, OK revisados.
  Disponibiliza referência TOP5 no **mesmo conjunto reservado**.
- Mesmo teste com zero NG liberados indevidamente informa
  `EXPLORATORY_NO_NG_MISSED_NOT_PRODUCTION_VALIDATED`,
  `production_approved=false`: amostras correlacionadas
  ou conjunto NG pequeno não comprovam zero risco em produção.
  Limite binomial 95% quando zero falhas é meramente
  ilustrativo e pressupõe independência não demonstrada.

**Execução na estação:**

```powershell
cd "C:\visionx-neural-main"
git pull origin central
python -m src.services.startup_regression.knn_selective_holdout_cli
```

**Arquivos gerados:**
`reports/startup_regression/knn_selective_holdout_*.json` e
`knn_selective_holdout_*.txt`. Enviar esses dois arquivos para
decidir próximos testes. `tests/test_knn_selective_holdout.py`
foi integrado ao workflow Windows de regressão.

**Estado inalterado:** produção KNN/CNN, dataset e
`main.py` não são modificados; gate de startup desativado.
Faltam validação em peças/lotes físicos separados, revisão
CNN FALTANDO V2 201/202, OCR e prova das três iluminações
antes de considerar o encerramento operacional.

---

### Auditoria NG da memória KNN (simulação somente leitura)

## 09/10/2026 — Auditoria experimental da discriminação NG da KNN

**Base observada em `memory_levels_20261009_173758_183510`**:
952 assinaturas humanas elegíveis; 925 `CONCORDA`, 27 `DIVERGE`
no teste leave-one-record-out (top-5). Entre 61 NG, 26 foram
erroneamente classificados como OK; entre 891 OK, apenas 1
foi incorretamente NG. A concordância total de 97,16% NÃO
representa segurança NG (sensibilidade NG = 35/61 = 57,38%).
Há 59 registros pertencentes a grupos de assinatura duplicada,
sem conflito exato de rótulos detectado no relatório original.

**Implementação autorizada: comparação offline, sem mudança operacional.**

`src/services/startup_regression/knn_ng_discrimination_audit.py`:
reutiliza `compare_anomaly_signatures` e
`KNNExpert._weighted_vote` no baseline. É proibido consultar o
próprio registro, sair da categoria/iluminação, aceitar evento
igual quando `event_id` é conhecido ou instanciar modelos.
A distância entre duas assinaturas é calculada uma vez e
reutilizada entre os cinco métodos diagnósticos:

- `BASELINE_TOP5`: voto inverso por distância existente;
- `SEM_DUPLICATAS_TOP5`: remove todas as assinaturas
  idênticas à consulta, reduz cópias dos vizinhos por hash;
- `BALANCEADO_3_POR_CLASSE`: até três vizinhos de cada classe,
  com média do peso inverso de distância por classe;
- `BALANCEADO_SEM_DUPLICATAS`: balanceamento após exclusão
  de cópias, empates e assinaturas contraditórias;
- `BALANCEADO_COM_REVISAO`: mesmo balanceamento e abstinência
  explícita quando similaridade máxima < 0,80, margem de
  voto NG em torno de 0,5 menor que 0,10, falta uma classe
  ou há conflito/empate. **Os limiares são hipóteses
  exploratórias não calibradas com conjunto independente.**

**Contrato de métricas:** cada modo contabiliza separadamente
`correct_NG`, `missed_NG_as_OK`, `review_NG`,
`correct_OK`, `false_NG_on_OK`, `review_OK`.
Revisão não é contada como detecção NG automática correta.
Acurácia de decisões automáticas divulga explicitamente
o denominador após abstenções; a taxa de revisão é informada.
Resultados por categoria são apresentados separadamente.

`src/services/startup_regression/knn_ng_discrimination_cli.py`
gera `reports/startup_regression/knn_ng_audit_*.json` e TXT.
`tests/test_knn_ng_discrimination_audit.py` exercita
voto baseline, isolamento estrito categoria/luz, exclusão de
cópias e eventos, balanceamento, revisão, rótulos conflitantes,
ausência de NG, proibição de writes e de inicialização de modelo.
Workflow Windows atualizado.

```powershell
cd "C:\visionx-neural-main"
git pull origin central
python -m src.services.startup_regression.knn_ng_discrimination_cli
```

**Não usar esta comparação como ganho confirmado em imagens novas.**
Amostras repetidas podem pertencer à mesma placa ou lote sem
`event_id` declarado; deduplicar vetores não substitui um
teste segregado por placa/lote/data. Antes de adotar qualquer
política em produção, calibrar exclusivamente em dados de treino,
validar em testes independentes (especialmente defeitos NG) e
manter revisão obrigatória em caso incerto. Nenhuma alteração em
`main.py`, `KNNExpert`, `public/dataset`, CNN FALTANDO V2
ou startup gate foi feita.

---

## Auditoria KNN em dois níveis (sem migração)

Após recuperar o inventário visual, o ODIN mantém os 815
registros históricos sem PNG vinculável, porém com assinatura
da anomalia registrada. A próxima etapa disponibiliza **duas
avaliações distintas e somente leitura**:

- **KNN de assinaturas:** teste leave-one-record-out com o
  comparador real e filtragem categoria/iluminação, sem consultar
  o próprio registro. Testa consistência de memória histórica,
  **não os 212 screenshots**.
- **Plano de índice KNN visual:** reextrai gabarito/teste e
  metadados OCR dos screenshots, cruza com registros v3/v2
  auditáveis e aponta lacunas de proveniência humana,
  iluminação e conflitos. Não cria registros `KNOWN` a partir
  do nome `ok_archive`/`ng_archive`.

```powershell
cd "C:\visionx-neural-main"
git pull origin central
python -m src.services.startup_regression.two_level_memory_diagnostic_cli
```

Saídas: `reports/startup_regression/memory_levels_*.json`
e `memory_levels_*.txt`. Enviar esses dois relatórios
para decidir o próximo passo. **Não muda KNN/CNN de produção,
não treina, não importa memórias e não ativa bloqueio de startup.**

---

## Recuperar evidências de memória legada (somente diagnóstico)

Após a reconciliação encontrar 815 registros `visionx.memory.v2`
sem PNGs de gabarito/teste, há um segundo comando para buscar
automaticamente PNGs ainda disponíveis, cruzar referências de JSONs,
hashes de conteúdo visual e tentar reconstrução com OCR somente
quando houver uma imagem de origem **ligada por hash**. Se só houver nome
explícito no mesmo diretório do JSON, permite análise provisória
sob `ORIGEM_JSON_LOCAL_SEM_HASH_PARA_REVISAO`, sem validar identidade.

```powershell
cd "C:\visionx-neural-main"
git pull origin central
python -m src.services.startup_regression.historical_evidence_recovery_cli
```

Busca em `public/dataset`, `public/ok_archive` e
`public/ng_archive`; não associa imagens por nomes/timestamps
sem prova por hash. Gera
`reports/startup_regression/evidence_recovery_*.json` e
`evidence_recovery_*.txt`. Os estados `PAR_RECONSTRUIDO_PARA_REVISAO`
e `DOIS_HASHES_DE_PARES_LOCALIZADOS_PARA_REVISAO` são
**simulações pendentes de revisão**, não registros KNN
automaticamente aprovados.

Nenhum arquivo de memória é alterado; não há retreinamento,
instalação de gate em `main.py`, mudança de operadores ou
migração automática. Detalhes em
[`docs/ODIN_STARTUP_REGRESSION_GATE.md`](docs/ODIN_STARTUP_REGRESSION_GATE.md).

---

## Compatibilidade de memórias antigas — diagnóstico somente leitura

A auditoria do ODIN encontrou **860 JSONs antigos excluídos por schema**
e 92 memórias verificáveis entre 952 registros. Foi acrescentado
o adaptador `legacy_memory_compat.py`, que inspeciona
os formatos legados **sem modificar os arquivos ou a KNN**.

A nova versão da mesma CLI detalha os schemas originais dos registros,
presença de confirmação humana, assinatura de anomalia, PNGs auditáveis,
deduplicação, hashes de imagem e compatibilidade potencial com
screenshots históricos. Uma correspondência simulada de memória antiga
**não** conta como reconhecimento KNN real e rótulos conflitantes
impedem aprovação.

```powershell
cd "C:\visionx-neural-main"
git pull origin central
python -m src.services.startup_regression.archive_reconciler_cli
```

Os relatórios `reconciliation_*.json` / `reconciliation_*.txt`
em `reports/startup_regression` permitem escolher o próximo passo
sem enviar os 952 JSONs/PNGs. CNN e operação normais, aprendizado e
gate do startup permanecem inalterados.

---

## Reconciliação automática do acervo e memória KNN (diagnóstico)

O comando abaixo investiga por código, no próprio computador, por que
a memória KNN não reconhece parte de `public/ok_archive` e
`public/ng_archive`. Nenhum envio manual de dataset é necessário.

```powershell
cd "C:\visionx-neural-main"
python -m src.services.startup_regression.archive_reconciler_cli
```

O programa verifica todos os JSONs em `public/dataset` e compara
os pares gabarito/teste, metadados, iluminação, assinaturas e
confirmação humana com cada PNG. Os relatórios
`reports/startup_regression/reconciliation_*.json` e
`reconciliation_*.txt` explicam a cobertura e mostram candidatos
de reconciliação. **Somente leitura: não migra, não treina,
não muda rótulos ou vereditos e não bloqueia o ODIN.**

Histórico do diagnóstico: CNN FALTANDO V2 = 201/202 e
MEMÓRIA KNN = 89/212 (122 lacunas e 1 OCR inválido).
O objetivo é encontrar as causas sem criar aprovações artificiais.
Detalhes: [`docs/ODIN_STARTUP_REGRESSION_GATE.md`](docs/ODIN_STARTUP_REGRESSION_GATE.md).

---

## 09/10/2026 — Correção: segunda verificação é MEMÓRIA KNN

O operador confirmou que **"CNN MEMÓRIA" significa a memória KNN
existente**, não outra rede CNN. A validação planejada é:

- **CNN FALTANDO V2:** FALTANDO, EMBORCADO, INVERTIDO, DESLOCADO;
  sem ADESIVO.
- **MEMÓRIA KNN exata verificada:** todas as categorias,
  inclusive MUITO ADESIVO. Exige exemplo humano exato no
  `public/dataset`, com mesma placa/peça/valor/iluminação e mesmo
  par visual. Ausência de registro = `SEM_COBERTURA`, não OK.
- Ambas precisam concordar com os rótulos visuais OK/NG.
  A CNN testa inferência de um modelo treinado; a KNN testa
  **recuperação do próprio histórico**, e não aprendizado cego.

O validador é **diagnóstico**, sem interferir no fluxo normal.
O bloqueio da inicialização ainda não foi ativado. Esta correção
**substitui** a seção anterior que mencionava segunda CNN ausente.

```powershell
cd "C:\visionx-neural-main"
python -m src.services.startup_regression.cnn_archive_validation_cli
```

---

## 09/10/2026 — Nova validação de inicialização por CNN (em integração)

O plano antigo de gate por múltiplos especialistas físicos foi substituído:
a validação obrigatória será feita exclusivamente por duas CNNs independentes.

- **CNN FALTANDO V2:** cobre FALTANDO, EMBORCADO, INVERTIDO e DESLOCADO;
  exclui MUITO ADESIVO.
- **CNN MEMÓRIA:** deve cobrir todas as categorias, inclusive MUITO ADESIVO.
- Ambas devem classificar corretamente **cada PNG elegível** em
  `ok_archive` e `ng_archive` usando seu checkpoint próprio. Revisão,
  classificação errada, ausência de modelo ou falha de cobertura reprova.
- A validação não treina, não consulta KNN/embeddings ou vizinhos e não
  roda o MoE antigo. Imagens antigas sem sufixo são SIDE; novas imagens
  SIDE/TOP/MID são avaliadas na luz correspondente.

**Disponível agora (diagnóstico não bloqueante):**

```powershell
cd "C:\visionx-neural-main"
python -m src.services.startup_regression.cnn_archive_validation_cli
```

O script escreve `reports/startup_regression/cnn_validation_*.json`
e `cnn_validation_*.txt`. A primeira CNN já está conectada;
a segunda **ainda não**: a branch central contém **KNN de memória
exata**, mas não apresenta uma classe/checkpoint identificável como
CNN MEMÓRIA. Ela será registrada como `MODEL_UNAVAILABLE`, sem criar
acerto artificial. O bloqueio em `main.py` somente será instalado
depois que o modelo real da CNN MEMÓRIA for localizado e validado,
para não interromper a operação por uma integração incompleta.

Documento mestre: [`docs/ODIN_STARTUP_REGRESSION_GATE.md`](docs/ODIN_STARTUP_REGRESSION_GATE.md).

---

## 09/10/2026 — Telemetria visual CNN FALTANDO v2 + KNN e debug XP

**Objetivo:** eliminar painéis vazios quando o ODIN decide com
__faltando_cnn_v2.py__ e/ou recuperação exata __KNOWN_KNN__.
**Escopo estritamente visual e de diagnóstico**: não muda motor, memória,
treinamento, consenso SIDE/TOP/MID, limiares produtivos ou comandos 0/1.

**Análise dos especialistas:**
- Widget CNN FALTANDO v2 na visão normal e nos três lanes SIDE, TOP e MID.
  Mostra categoria AOI original, rota, score NG não calibrado, complemento
  OK (não probabilidade de acerto), status de inferência, iluminação,
  verificação e digest abreviado do checkpoint.
- Widget KNN exato quando essa foi a rota efetiva, com rótulo humano;
  não declara que executou uma CNN que não participou.
- Nos eventos multilight, o motor atual de cada luz aparece sem os
  cards físicos antigos vazios. As telas de adesivo permanecem intactas.

**Decisão e confiança:**
- CNN: visualiza score NG **não calibrado**; não apresenta os percentuais
  como acurácia/certidão de que a peça está OK.
- Multilight: lista os votos SIDE/TOP/MID, o estado do consenso e a
  elegibilidade supervisionada, que continuam calculados pelo motor real.
- KNN: rótulo humano recuperado de PNGs exatos, sem percentuais
  fictícios de similaridade não calculada.

**Influência dos motores:**
- Mostra uma linha CNN por luz realmente inferida, com score NG original.
  Em fusão multilight, são **votos independentes**, não uma soma ponderada
  de porcentagens inventadas.
- Caso KNOWN_KNN registra que a decisão se originou do registro humano
  exato; se uma luz não usou CNN, não recebe score CNN.
- Motores físicos legados mantêm sua visualização já existente.

**Memória de anomalias KNN:**
- NEW_CNN = KNN pesquisada antes da CNN, **nenhum par exato humano**;
  não significa que similaridade da KNN seja 0%.
- KNOWN_KNN = histórico humano exato, identifica OK/NG e origem.
- MULTILIGHT_MIXED = identifica quais luzes usaram KNN e quais usaram CNN.
  Não desenhar barras 0% em ausência de medição.

**Debug copiável do XP:**
- Resumo visível da CNN, checkpoint SHA-256, status, score NG local,
  pontuações e rotas SIDE/TOP/MID, consenso, motivo e status de
  supervisão, além de bloco KNN (match exato e rótulo humano).
- Preserva a estrutura JSON e as análises SIDE/TOP/MID detalhadas;
  os antigos campos de ausência física/INVERTIDO sem cálculos deixam
  de poluir o bloco inicial quando só a CNN foi usada.
- A fusão mantém **os scores reais de cada luz** em
  __cnn_v2_light_diagnostics__; não reaproveita os valores apenas SIDE.

**Teste de regressão:** __tests/test_neural_telemetry_panels.py__, com
fixture INVERTIDO SIDE/TOP/MID de scores distintos baseado em captura
real de 09/10/2026. Os testes comprovam renderização e mapeamento
dos dados, **não avaliam sensibilidade da CNN a novos NG físicos**.


---

## 09/10/2026 — CNN FALTANDO v2 em FALTANDO / EMBORCADO / INVERTIDO / DESLOCADO

**Integração por categoria visual de ausência:** todas as quatro categorias
usam a CNN FALTANDO v2 para **novos pares** de gabarito/teste em Teste,
Sombra e Produção. **MUITO ADESIVO** e sinônimos continuam no especialista
dedicado. Memória KNN exata, humana e segregada por categoria original tem
prioridade, sem liberar variações aproximadas por semelhança.

**Modo Produção supervisionado:** CNN pode enviar **0=OK ou 1=NG** só com
consenso completo SIDE/TOP/MID da CNN, três scores conclusivos, mesmo
checkpoint SHA verificado e nenhum sinal de revisão. Aguarda 2000 ms antes
do envio; **Space** suspende/retoma o julgamento enquanto ainda não foi
transmitido. Divergência, uma única iluminação, mistura com KNN, falha de
modelo, score duvidoso e revisão exigem o operador. Teste e Sombra não
introduzem o envio automático. Sem mudança na CNN DESLOCADO cancelada.

**Atenção:** concordância histórica no dataset NÃO garante detecção de
NG inéditos. A mudança exige validação supervisionada na linha; o botão
Space não é um mecanismo de parada física depois que um comando foi enviado.
Ver [procedimento detalhado](docs/FALTANDO_CNN_DATASET_PREPARATION.md).

---

## 09/10/2026 — Auditoria visual transversal com CNN FALTANDO v2

A categoria da AOI é tratada como hipótese de classificação, não como
verdade física. Foi disponibilizado um **replay offline em todas as categorias**
com CNN FALTANDO v2, sem desenho, sem KNN e sem enviar 0/1 para o XP.
As proteções operacionais permanecem inalteradas até verificar os NG reais
fora da categoria FALTANDO. Execute
`python -m src.scripts.audit_faltando_cross_category` e consulte
[documentação FALTANDO](docs/FALTANDO_CNN_DATASET_PREPARATION.md).

---

## STATUS FINAL — CNN DESLOCADO: DESENVOLVIMENTO ABORTADO (08/10/2026)

**Decisão do operador:** suspender definitivamente esta linha de desenvolvimento
até uma eventual nova decisão expressa. **0 NG DESLOCADO reais**; não é possível
validar detecção de deslocamento físico, medir falsos OK de NG nem autorizar
substituição do motor operacional. **Não retomar treinamento, desenho de máscaras,
diagnósticos geométricos ou ativação de checkpoint como continuação deste plano.**

**Placar histórico (métricas de tarefas diferentes):** CNN v1 **0/6 OK de
desenvolvimento**; CNN v2 **31/34 OK conhecidos** no replay sem KNN, com
**3 falsos NG** e **0 NG reais avaliados**; geometria v1 **7/34 com métricas
disponíveis** (não classificação); geometria v1.1 **0/34 registros aceitos**.
As máscaras v3/v3.1 e o plano one-class **não produziram CNN v3 validada**.

**[Retrospectiva técnica, metodologia, falhas e lições](docs/DESLOCADO_CNN_POSTMORTEM_2026-10-08.md)**

**Os comandos e as propostas das seções antigas abaixo são histórico, não
instruções para continuar o projeto.** O ODIN operacional, a CNN FALTANDO, as
imagens do acervo e os checkpoints históricos não foram alterados por esta decisão.

---

## Diagnóstico DESLOCADO v1.1 — disponível para execução

Foi criada uma alternativa ao método de registro visual global da v1:
**ORB + AKAZE / RANSAC**, com bloqueios geométricos, comparação automática
com a v1 e SEM máscaras manuais, KNN, CNN treinada ou alterações de Produção.
A utilidade real será avaliada nos 34 pares OK da fábrica.

`python -m src.scripts.diagnose_deslocado_ok_geometry_v11`

Consulte [o protocolo DESLOCADO](docs/DESLOCADO_CNN_DATASET_AND_TRAINING.md).

---

## DESLOCADO — diagnóstico automático sem desenho (etapa disponível)

`python -m src.scripts.diagnose_deslocado_ok_geometry` analisa todo o
acervo DESLOCADO OK, conferindo hashes e cobertura do inventário e emitindo
métricas geométricas exploratórias, **sem máscaras manuais, KNN, CNN, treino
ou alteração da Produção**. Isso não classifica defeitos NG. Consulte
[os procedimentos](docs/DESLOCADO_CNN_DATASET_AND_TRAINING.md).

---

## CNN DESLOCADO — plano novo sem máscaras manuais

A revisão de máscaras v3/v3.1 por desenho foi **descontinuada como requisito**.
O próximo experimento usará pares **OK** e aprendizado de normalidade,
com invariância à inscrição e iluminação, sem KNN. Não há NG DESLOCADO
reais para certificar a rejeição de defeitos. Nenhum modelo ou motor operacional
foi alterado nesta mudança de diretriz.

Consulte [o protocolo de experimentos](docs/DESLOCADO_CNN_DATASET_AND_TRAINING.md).

---

## CNN DESLOCADO v3.1 — máscaras reais (offline)

O catálogo v3 anterior registra apenas **retângulos**. O refinamento v3.1
produz propostas de máscaras binárias com revisão humana obrigatória,
editor de pixels e exclusão explícita de recortes cortados. Nada é treinado
ou ligado ao motor operacional. Execute o fluxo no
[guia DESLOCADO](docs/DESLOCADO_CNN_DATASET_AND_TRAINING.md).

---

# VisionX Neural

## CNN DESLOCADO v3 — verificação da máscara do componente

As três imagens SIDE que a CNN v2 confundiu com NG
mostram marcações internas diferentes, embora os corpos
dos componentes pareçam alinhados. O simulador v2,
além disso, moveu o caractere `104`, não o corpo inteiro.

Implementei um **gate de revisão do corpo físico** que
gera `body_masks_review.json` e previsualizações de
cada par gabarito/teste. Todas as caixas começam
**sem aprovação**, e precisam ser verificadas antes
do próximo treino:

```powershell
python -m src.scripts.prepare_deslocado_body_masks_v3
```

Existe revisão gráfica opcional:
`python -m src.scripts.review_deslocado_body_masks_v3 --review "CAMINHO\\body_masks_review.json"`
(`a` aprovar, `e` editar, `s` pular, `q` sair).
Valide as caixas confirmadas com
`python -m src.scripts.prepare_deslocado_body_masks_v3 --review "CAMINHO\\body_masks_review.json"`.
O arquivo de saída validado gera previews verdes.

Nenhuma CNN v3 foi treinada e o motor DESLOCADO
permanece físico. Veja
[documentação DESLOCADO](docs/DESLOCADO_CNN_DATASET_AND_TRAINING.md).

---


## CNN DESLOCADO v2 — replay completo: 31/34 OK

O replay real de `ok_archive` processou 34 imagens e
24 eventos da categoria DESLOCADO, sem consulta KNN:
**31/34 OK reconhecidos**, **3 falsos NG**, todos
na iluminação SIDE legada; TOP/MID 5/5 cada.
O modelo continua candidato, pois não há NG real
e a v2 sintética deslocou parte da inscrição `104`,
não o componente inteiro.

A rotina `python -m src.scripts.diagnose_deslocado_ok_failures`
gera painéis gabarito/teste/diferença para as três falhas,
a serem examinados antes de retreinar.
**Não trocar o motor operacional pelo modelo OK-only.**
Consulte [documentação DESLOCADO](docs/DESLOCADO_CNN_DATASET_AND_TRAINING.md).

---


## Replay completo dos OK DESLOCADO com CNN v2

Use `python -m src.scripts.replay_deslocado_ok_v2` para
avaliar **todos os arquivos DESLOCADO de `ok_archive`**,
incluindo SIDE legado e SIDE/TOP/MID, com o checkpoint v2
existente. O script verifica cobertura integral, hash dos
arquivos e relata todos os falsos NG por imagem e evento
em `reports/deslocado_neural/replays/`.

Os previews fornecidos mostraram que o proxy v2 deslocou
somente parte da inscrição `104`, não o resistor inteiro.
Assim, **acertar 100% dos OK não basta para substituir
o motor DESLOCADO**: sem NG reais, a rede que responde
sempre OK também passaria. A integração física permanece
inalterada. Veja
[documentação DESLOCADO](docs/DESLOCADO_CNN_DATASET_AND_TRAINING.md).

---

## CNN DESLOCADO v2 — correção do treinamento experimental

A CNN DESLOCADO v1 concluiu 15 épocas e acertou os proxies
artificiais de desenvolvimento, mas errou **todos os seis OK reais**
reservados (**0/6**). Por isso, foi reprovada.

A nova v2 utiliza uma hipótese de máscara de componente para deslocar
a peça em vez de mover um patch inteiro; também gera OK com a mesma
reconstrução, reduzindo pistas de artefato. Mantém as três luzes,
holdout agrupado por placa/componente e diagnóstico por imagem.
O requisito para avançar na avaliação de desenvolvimento é
**zero falsos NG entre os OK reservados**. Como ainda não há NG
reais DESLOCADO, nenhum checkpoint é autorizado à Produção.

Para testar no PC da fábrica: `python -m src.scripts.train_deslocado_cnn_v2 --epochs 25`.
Consultar [documentação DESLOCADO](docs/DESLOCADO_CNN_DATASET_AND_TRAINING.md).

---

## CNN DESLOCADO — nova especialidade em preparação

A categoria **DESLOCADO** passa a ter pipeline próprio de dados, modelo
e aprendizado incremental, espelhando a estrutura da CNN FALTANDO.
**Ainda não há NG DESLOCADO real**: o treinamento inicial utiliza OK
e alterações locais sintéticas apenas como proxy experimental.

Execute `python -m src.services.deslocado_neural_dataset` para
extrair o acervo e `python -m src.scripts.train_deslocado_cnn --epochs 15`
para inicializar o checkpoint. Novos rótulos humanos de
DESLOCADO, em Teste/Produção/Sombra, são coletados pela fila
incremental com pesos **apenas candidatos**.

A CNN DESLOCADO **não está ativa na decisão**: os motores físicos
permanecem, pois não há NG reais independentes para avaliar
sua capacidade de detectar deslocamento. Veja
[dataset e treinamento DESLOCADO](docs/DESLOCADO_CNN_DATASET_AND_TRAINING.md).

---



![Python](https://img.shields.io/badge/Python-100%25-3776AB?style=for-the-badge&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Vis%C3%A3o%20Computacional-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![PyQt6](https://img.shields.io/badge/PyQt6-Interface-41CD52?style=for-the-badge&logo=qt&logoColor=white)
![IA](https://img.shields.io/badge/IA-Inspe%C3%A7%C3%A3o%20Visual-111827?style=for-the-badge)

**VisionX Neural** é um sistema experimental de visão computacional e inteligência artificial para apoio à inspeção visual de componentes eletrônicos em ambiente industrial.

O objetivo do projeto é atuar como um módulo inteligente de análise visual, comparando imagens de referência com imagens capturadas durante o processo, identificando possíveis anomalias, registrando evidências e apoiando a tomada de decisão entre **OK** e **NG**.

---

## Identidade visual

A interface operacional é apresentada ao usuário como **ODIN - Observador Digital Inteligente**. O nome técnico do repositório, schemas e identificadores internos `visionx` permanecem preservados por compatibilidade.

---

## Visão geral

O sistema foi desenvolvido em **Python** com interface em **PyQt6**, combinando técnicas de visão computacional clássica, análise de similaridade visual, extração de características e mecanismos de aprendizado incremental.

A aplicação foi pensada para cenários onde uma máquina, câmera ou estação de inspeção precisa de um apoio adicional para analisar regiões críticas da peça, reduzindo a dependência de validações totalmente manuais e criando histórico visual para melhoria contínua.

---

## Demonstração visual

### Deep Debugger — SSIM, anomalia e XOR Diff

![Deep Debugger com análise SSIM e XOR Diff](docs/images/01-deep-debugger-ssim-xor.png)

### DNA Semântico e telemetria de deslocamento

![Deep Debugger com DNA semântico e telemetria de deslocamento](docs/images/02-deep-debugger-dna-shift.png)

---

## Principais recursos

- Interface desktop para monitoramento técnico em tempo real.
- Painéis inferiores responsivos a partir de **DECISÃO E CONFIANÇA**: em notebooks, cards e ações são empilhados/refluídos para preservar leitura e toque; em monitores grandes, decisão, memória, iluminação e ações ocupam múltiplas colunas. Arquivos OK/NG, diagnóstico da captura e os três indicadores SVG da barra inferior também acompanham o breakpoint.
- **Imagens da inspeção responsivas**: gabarito, teste e respectivos epicentros reescalam o pixmap sempre que o próprio viewport muda de tamanho. A divisória entre **IMAGENS DA INSPEÇÃO** e **ANÁLISE DOS ESPECIALISTAS** deixou de ser ajustável pelo operador; o layout reserva automaticamente uma área estável e responsiva para manter as imagens inteiras, sem o efeito de “zoom” causado pelo arraste manual.
- **Análise dos especialistas com navegação horizontal**: o painel normal mantém uma barra horizontal sempre visível; durante qualquer ciclo multilight, SIDE/TOP/MID usam uma barra horizontal mestre única que sincroniza os especialistas das três iluminações. O Modo Produção também percorre essa barra automaticamente durante a apresentação.
- Feedback visual temporário das teclas operacionais: `0 = OK`, `1 = NG` e setas de iluminação `← TOP / ↓ SIDE / → MID`, sem bloquear a interface.
- Card flutuante de iluminação atual, exibindo `TOP`, `SIDE` ou `MID` somente quando a análise termina; ele aparece junto com o veredito final e desaparece sincronizado com os demais feedbacks ao encerrar o julgamento.
- **Inspeção multilight geral na AOI**: todo ciclo recebido do Windows XP com uma categoria AOI válida trata `SIDE`, `TOP` e `MID` como três observações da **mesma peça e do mesmo event_id**. A primeira SIDE inicia automaticamente `PRESS_LEFT → TOP → PRESS_RIGHT → MID → PRESS_DOWN → SIDE`; cada iluminação percorre o mesmo pipeline técnico e somente depois das três análises existe um julgamento final. `MUITO ADESIVO` preserva a fusão física especializada de `src/core/adhesive_multilight_fusion.py` e o perfil MID `mid_bright_resin_v1`; as demais categorias usam `src/core/multilight_fusion.py`, que confirma evidência forte/corroborada e envia divergências isoladas para revisão. **Copiar debug** inclui SIDE/TOP/MID e a fusão final; **Copiar imagem** gera uma única evidência composta SIDE/TOP/MID lado a lado. A captura local MSS permanece monoimagem, pois não controla a sequência de iluminação da AOI.
- Overlay de estado da IA no canto superior direito, exibindo `FALHA FALSA`, `DEFEITO REAL` ou `REVISÃO OBRIGATÓRIA`, sem porcentagens ou métricas. `FALHA FALSA` usa verde; `DEFEITO REAL` e `REVISÃO OBRIGATÓRIA` usam vermelho. Ele permanece fixo durante a análise e, quando o operador julga com `0/1`, desaparece sincronizado com o fade-out do feedback de tecla. O fundo geral permanece neutro em todos os estados.
- **Modo Produção autônomo v1 validado operacionalmente**: o contrato de julgamento, pausa por `Space`, contador, precisão, média de tempo, intervenção e retomada automática foi validado na AOI real. As métricas agora formam uma **sessão diária persistente**: `OK AUTO`, `NG AUTO`, `MANUAL`, `ANÁLISES`, precisão e acumuladores da média de tempo são salvos fora do repositório e restaurados durante todo o mesmo dia, sobrevivendo a fechamento/reabertura do ODIN, troca de modo e atualização do código. A sessão só começa zerada quando a data local muda. O refinamento visual atual torna a apresentação mais lenta e também percorre horizontalmente **ANÁLISE DOS ESPECIALISTAS**. `FALHA FALSA` continua enviando `0 = OK`; `DEFEITO REAL/NG` e `REVISÃO OBRIGATÓRIA` continuam aguardando o operador. O Modo Teste permanece inalterado.
- **OCR contextual da interface AOI**: `Board`, `Parts` e `Value` recebem pós-processamento específico por campo. Artefatos de borda como `[` são removidos; operandos de expressões comparativas são normalizados somente em contexto numérico, incluindo confusões como `I/i/l → 1`, `O/o → 0` e `$ / S → 5`. `Parts` também normaliza apenas o sufixo numérico (`u2~s → U2~5`) e, quando ainda não forma uma referência válida, faz uma segunda leitura dirigida da célula para casos como `RI~5 → R3~5`, sem hardcode do componente.
- Comparação entre imagem de **gabarito** e imagem de **teste**.
- Análise visual com métricas de similaridade e diferença estrutural.
- Painel de depuração para investigação da decisão da IA, com **Copiar debug** e **Copiar imagem** disponíveis tanto para frames recebidos do Windows XP quanto para capturas locais MSS.
- Classificação assistida entre imagem **OK** e possível defeito **NG**.
- Proteção de ausência física dual-scale: o epicentro local é combinado, quando necessário, com uma ROI contextual maior para detectar componentes ausentes que ainda parecem semelhantes em um patch pequeno; `FALTANDO` e a guarda transversal de `EMBORCADO/DESLOCADO/INVERTIDO` terminam na mesma fusão central, mantendo categoria e memória isoladas.
- **FALTANDO com footprint preservado — correção implementada, aguardando validação real**: o falso negativo de 07/10/2026 mostrou componente fisicamente ausente, `missing_is_defect=True` e `physical_score=0.88`, mas a silhueta/pads preservaram geometria e o KNN `OK ≈ 90,4%` venceu. O especialista agora possui uma rota dedicada que só promove `missing_hard_absence` quando `geometry_only` está contradito por correlação coarse praticamente nula e existe concordância entre ROI local, contexto dual-scale e motores estrutural/semântico. Nessa rota, massa global invariável não devolve autoridade ao KNN; a testemunha OK quase exata de 99,5% continua preservada como proteção.
- **Active Learning multilight por iluminação**: após um único julgamento humano da peça, o dataset pode persistir três memórias relacionadas ao mesmo `event_id`: `SIDE`, `TOP` e `MID`. As três reutilizam o mesmo OCR (`Board/Parts/Category/Value`) e o mesmo rótulo humano OK/NG, mas preservam a análise local e a identidade da iluminação. A consulta KNN é isolada por **categoria + iluminação**; memórias antigas sem `lighting_mode` são tratadas como `SIDE`. Cada memória mantém três escalas visuais — epicentro, contexto maior do componente e quadro completo da área de inspeção — para não perder defeitos que estejam fora do quadrado menor. O frame bruto da AOI também pode ser preservado para auditoria, sem virar entrada direta do KNN. A deduplicação do dataset considera `Board + Parts + categoria + iluminação + conteúdo visual exato`: um SIDE legado idêntico não é salvo novamente, enquanto TOP/MID continuam independentes. NG repetido preserva um JSON de memória por observação, mas não duplica a imagem pesada; OK redundante mantém a política de protótipos existente.
- Arquivo visual NG: inicia **ativado por padrão** e salva em `public/ng_archive/` a evidência completa do evento XP. Para qualquer ciclo multilight completo da AOI, o mesmo julgamento arquiva separadamente as três imagens completas `SIDE/TOP/MID` da mesma peça. A fila faz deduplicação persistente por conteúdo visual: se uma imagem pixel a pixel idêntica já existir no arquivo, ela não é salva novamente, mesmo em outro evento ou após reiniciar o ODIN. O `event_id` continua impedindo eco do mesmo julgamento.
- Arquivo visual OK: inicia **ativado por padrão**, fica logo abaixo do controle NG e salva em `public/ok_archive/` cada julgamento humano OK, tanto para XP quanto MSS. Para qualquer ciclo multilight completo da AOI, salva separadamente `SIDE/TOP/MID` da mesma peça. A mesma deduplicação persistente por conteúdo visual é usada: imagens idênticas não são repetidas; imagens diferentes continuam sendo preservadas.
- Suporte a fluxo de **active learning**, permitindo melhorar a base de exemplos com validação humana.
- Organização modular em camadas de configuração, núcleo, serviços, interface e utilitários.

---

## Técnicas utilizadas

O projeto combina diferentes abordagens para aumentar a confiabilidade da análise visual:

| Técnica | Uso no sistema |
|---|---|
| **OpenCV** | Tratamento de imagem, recortes, comparação visual e operações de visão computacional. |
| **SSIM** | Medição de similaridade estrutural entre referência e imagem analisada. |
| **XOR Diff** | Visualização das regiões que apresentam diferença relevante. |
| **PyTorch** | Base para módulos de rede neural e análise comparativa. |
| **KNN / Dataset local** | Apoio à decisão com base em amostras salvas. |
| **PyQt6** | Construção da interface desktop e painéis de depuração. |
| **mss** | Captura rápida de tela para integração com ambiente de inspeção. |

---

## Aprendizado incremental das CNNs (Teste / Produção / Sombra)

Uma decisão humana `OK` ou `NG` para **CASO NOVO • CNN FALTANDO v2**
é salva normalmente e dispara treino local em segundo plano
imediatamente, inclusive se IA e operador concordarem.
Os pares gabarito/teste SIDE/TOP/MID são agrupados em um evento.
O treinamento não congela a estação ou comandos XP.

O sistema usa replay dos casos antigos para evitar esquecimento,
salva um checkpoint candidato e só troca o modelo ativo se
**todos os exemplos históricos e confirmados** continuarem
corretos. Se falhar, preserva os pesos atuais.
Nunca aprende rótulos `production_auto`; não habilita auto-OK
ainda, pois os NG inéditos TOP/MID seguem sem validação
independente. Os arquivos da fila, logs e pesos ficam locais em
`reports/neural_online/`, ignorados pelo Git.
A estrutura `SPECIALIST_TRAINERS` permite criar treinadores
próprios para futuras CNNs. [Detalhes](docs/FALTANDO_CNN_DATASET_PREPARATION.md).

---

## Roteamento inteligente da inspeção — memória KNN ou especialistas

Antes de iniciar a análise de um componente, o ODIN verifica se o
**par gabarito/teste** já consta em um **registro humano validado da
memória KNN**, com a mesma placa, componente, categoria, iluminação
e valor da AOI. Quando o par é **exatamente igual**, recupera seu
rótulo OK/NG da memória, dispensando motores/CNN. Casos novos não
recebem voto KNN: `FALTANDO` segue para CNN v2 e outras categorias
seguem para seus motores. Um registro contraditório ou entrada
inválida exige revisão. Similaridade aproximada não é suficiente.

O painel mostra **CASO CONHECIDO • MEMÓRIA KNN** ou
**CASO NOVO • CNN/MOTORES**, com tooltip explicativo e, em
multilight, a rota de cada luz. A CNN FALTANDO experimental
continua sem AUTO-OK em Produção; um evento com pelo menos
uma luz CNN nova também requer confirmação do operador.

Este critério é conservador: registros sem os dois PNGs ou
sem rótulo comprovadamente humano **não** são reconhecidos
automaticamente. Veja
[documentação do roteador](docs/FALTANDO_CNN_DATASET_PREPARATION.md).

---

## CNN FALTANDO v2 na análise normal do ODIN

O replay real da CNN v2 obteve **117/117 imagens (67/67 eventos) corretos**
nos arquivos `ok_archive/ng_archive` sem KNN. A integração em
`main.py` encaminha apenas `FALTANDO` diretamente para a
**CNN v2 carregada do checkpoint local fixado por SHA-256**;
as outras categorias mantêm o MoE anterior. SIDE/TOP/MID e
capturas SIDE legadas são suportados. Sem checkpoint válido,
a análise exige `REVISÃO OBRIGATÓRIA`. A produção **não
envia OK automático** de resultado experimental CNN: o
operador confirma 0/1, mesmo quando a rede diz FALHA FALSA.
O replay de imagens usadas no treino **não é teste cego**.
Mais detalhes em [documentação FALTANDO](docs/FALTANDO_CNN_DATASET_PREPARATION.md).

---

## CNN FALTANDO v2 — replay de todos os arquivos OK/NG

O comando `python -m src.scripts.replay_faltando_cnn_v2` executa
inferência offline (sem KNN) em todos os PNGs FALTANDO de
`public/ok_archive/` e `public/ng_archive/`, conferindo que não
há fotos omitidas, e produz resultados por iluminação, imagem e
evento em `reports/faltando_neural/replays/`.
O modelo é o **checkpoint v2 já treinado**, não reentreinado.
Aprovar 100% do acervo conhecido é **teste de regressão histórica**,
não prova de generalização, pois há imagens vistas no treino.
O modo Produção e a lógica de julgamento não foram alterados.
Veja [documentação FALTANDO](docs/FALTANDO_CNN_DATASET_PREPARATION.md).

---

## Resultado real da CNN FALTANDO v2 (08/10/2026)

Na validação de **desenvolvimento** da v2, após 25 épocas na CPU,
a rede acertou **13/13 eventos (11 OK e 2 NG)**, recuperando os dois
NG SIDE que a v1 não detectava. O modelo original selecionou
a época 18 como checkpoint; o código foi corrigido para escolher
a menor perda efetiva nas próximas execuções.
**Acurácia de 100% nesse conjunto reutilizado não constitui
teste cego nem aprovação para produção**: ainda faltam
NG TOP/MID e novos defeitos independentes.
Ver [histórico e limitações](docs/FALTANDO_CNN_DATASET_PREPARATION.md).

---

## CNN FALTANDO v2 — treinamento experimental e diagnóstico real v1

O primeiro treinamento da v1 concluiu 25 épocas sobre 117 frames/67 eventos,
porém na validação de desenvolvimento classificou **13/13 eventos como OK**
(11 OK corretos, **2 NG liberados como OK**, recall NG 0%).
Não será integrado em Produção.

A nova CNN v2 compara gabarito/teste e diferença visual diretamente,
com imagem integral e região central ampliada. Treina com sampler balanceado
e gera relatório por evento/luz e curva de treinamento. A v1 permanece
intacta. Execute `python -m src.scripts.train_faltando_cnn_v2 --epochs 25 --device cpu`
após `git pull origin central`; veja
[documentação CNN FALTANDO](docs/FALTANDO_CNN_DATASET_PREPARATION.md).
Pesos continuam experimentais e não alteram o ODIN operacional.

---

## Treinamento experimental da CNN FALTANDO

Após extrair os pares com `python -m src.services.faltando_neural_dataset`,
execute `python -m src.scripts.train_faltando_cnn --epochs 25 --device cpu`.
A rede compara gabarito/teste, usa SIDE histórico e grupos OK SIDE/TOP/MID
consistentes por nome+OCR (sem inventar event_id), e salva pesos candidatos
e métricas em `reports/faltando_neural/models/`. Por solicitação do operador,
o treinamento usa os rótulos das pastas sem exigir o painel de revisão manual.
O checkpoint é **experimental e não está habilitado em Produção**: não há
NG TOP/MID, e desempenho em holdout com poucos NG não certifica segurança.
Detalhes em [Treinamento CNN FALTANDO](docs/FALTANDO_CNN_DATASET_PREPARATION.md).

---

## Qualificação visual offline CNN FALTANDO

Após preparar o acervo, execute `python -m src.ui.faltando_neural_review`
para revisar os pares gabarito/teste, confirmar OK/NG/recorte inválido e
validar manualmente trincas SIDE/TOP/MID. As decisões são salvas
automaticamente em `qualification.json` no staging local.
Sugestões dHash de proximidade visual **não** alteram classificações.
Não treina CNN nem afeta a operação. Consulte
[Qualificação visual FALTANDO](docs/FALTANDO_CNN_DATASET_PREPARATION.md).

---

## Preparação offline do dataset para CNN FALTANDO

Ferramenta disponível: `python -m src.services.faltando_neural_dataset`.
Reusa a extração gabarito/teste da AOI e produz pares derivados e manifestos
locais em `reports/faltando_neural/`. Não treina modelo, altera rótulos
ou interfere na Produção. Antes do treino, todos os exemplos exigem revisão
humana, incluindo a identidade dos eventos SIDE/TOP/MID. Consulte
[Preparação CNN FALTANDO](docs/FALTANDO_CNN_DATASET_PREPARATION.md).

---
## Planejado — validação obrigatória do acervo OK/NG na inicialização

**Ainda não implementado.** A evolução planejada é reanalisar **todos** os
screenshots de `public/ok_archive/` e `public/ng_archive/` antes de abrir
o ODIN operacional. Evidências antigas sem sufixo serão tratadas como
**SIDE monoimagem**, com comparação estrita ao rótulo confirmado; novos
eventos SIDE/TOP/MID serão avaliados pela **fusão final única** da peça,
não pela exigência de que as três luzes coincidam individualmente.

O gate deverá bloquear a operação em caso de regressão, revisão,
imagem inválida ou evento incompleto, apresentar relatório de diagnóstico
e nunca comandar a AOI ou modificar o dataset durante o replay. Eventos
multilight novos exigirão manifesto com `event_id`, OCR compartilhado,
rótulo e vínculo confiável das três imagens. A implementação começará
por inventário/qualificação do acervo real e será executada em etapas.

**Etapa 2 disponível — replay SIDE histórico SEM MEMÓRIA (diagnóstico).**
Com os módulos do repositório atualizados, executar:

```powershell
cd "C:\visionx-neural-main"
python -m src.services.startup_regression.side_replay
```

O comando reprocessa os **119 screenshots SIDE históricos** com o mesmo
extrator de barras/OCR e motores visuais do ODIN, **sem construir ou consultar
o KNN, sem acessar o dataset de memória e sem salvar imagens**. Os resultados
vão para `reports/startup_regression/side_replay_<data>.json` e
`side_replay_<data>.txt`. Qualquer imagem não classificável por OCR ou falha
de um especialista aparece como `INVÁLIDO` e não é aprovada.
Os 90 PNGs SIDE/TOP/MID explícitos ficam para a Etapa 3, que também deverá
ignorar a memória. Este modo NÃO altera a decisão de produção nem bloqueia
a abertura atual do ODIN.

**Telemetria física do replay SIDE (Etapa 2 em diagnóstico):** a primeira
execução do acervo histórico encontrou 17/119 casos aprovados (17 NG),
101 falsos NG entre casos OK e 1 OCR inválido. O replay agora produz
`cases[].telemetry` no JSON com trilha por especialista
(`raw_score`, `threshold`, `effective_score`, `final_influence`,
motor dominante e regra) e `geometry` (gabarito/teste completos, caixa
global, epicentro, anomalias e caixas dos motores). O TXT apresenta
evidências de **todos** os OK e NG para comparação. A telemetria é coletada
após a inferência, não altera vereditos, e a consulta KNN continua proibida.
Executar novamente o comando acima e enviar os dois relatórios atualizados
para investigação. **Nenhum bloqueio de startup foi ativado.**

**Etapa 1 disponível — inventário de leitura (não é gate de decisão).**
Com o código atualizado, executar no PowerShell:

```powershell
cd "C:\visionx-neural-main"
python -m src.services.startup_regression
```

Serão criados `reports/startup_regression/inventory_<data>.json` e
`inventory_<data>.txt` com quantidades OK/NG, iluminação legada e explícita,
dimensões, problemas de integridade, duplicatas e pendências de associação
multilight. O script não modifica imagens ou dataset; não executa OCR nem
classificação OK/NG. O gate de bloqueio continuará desativado até as etapas
seguintes.

**Especificação e checklist de implementação:**
[`docs/ODIN_STARTUP_REGRESSION_GATE.md`](docs/ODIN_STARTUP_REGRESSION_GATE.md).

---

## Arquitetura planejada

O projeto foi organizado em quatro pilares principais:

1. **Extrator Visual**  
   Monitora a tela ou fonte de imagem, captura regiões de interesse e prepara os dados para análise.

2. **Cérebro Comparativo**  
   Compara gabarito e teste usando visão computacional, métricas visuais e modelos de IA.

3. **Display HUD / Painel de Controle**  
   Exibe o diagnóstico, métricas de confiança, visualizações intermediárias e ações disponíveis.

4. **Active Learning**  
   Permite salvar exemplos aprovados ou rejeitados, alimentando um dataset local para melhoria contínua.

---

## Estrutura do projeto

```txt
visionx-neural/
├── public/
│   ├── debug_crop/
│   ├── debug_ocr/
│   ├── ng_archive/
│   └── ok_archive/
├── src/
│   ├── config/
│   ├── core/
│   ├── scripts/
│   ├── services/
│   ├── ui/
│   └── utils/
├── main.py
├── estrutura_projeto.md
└── .gitignore
```

### Descrição das principais pastas

| Pasta / arquivo | Função |
|---|---|
| `main.py` | Ponto de entrada da aplicação. Inicializa a interface principal. |
| `src/config/` | Centralização de configurações, caminhos e constantes. |
| `src/core/` | Núcleo de processamento e regras principais da análise visual. |
| `src/services/` | Serviços auxiliares de captura, processamento ou comunicação. |
| `src/ui/` | Componentes de interface gráfica. |
| `src/utils/` | Funções utilitárias usadas pelo sistema. |
| `public/debug_crop/` | Saídas e recortes usados para depuração visual. |
| `public/debug_ocr/` | Arquivos de apoio e depuração relacionados a OCR. |
| `public/ng_archive/` | Evidências NG do Windows XP salvas somente quando o toggle "Salvar imagens NG" está ativado. Usa exatamente o mesmo frame completo de "Copiar imagem XP"; não alimenta o KNN. |
| `public/ok_archive/` | Evidências OK confirmadas pelo operador, vindas de XP ou MSS, salvas somente quando "Salvar imagens OK" está ativado. Usa a mesma evidência completa de "Copiar imagem"; não alimenta o KNN. |

---

## Instalação

Clone o repositório:

```bash
git clone https://github.com/carlosdaniel003/visionx-neural.git
cd visionx-neural
```

Crie um ambiente virtual:

```bash
python -m venv .venv
```

Ative o ambiente virtual:

```bash
# Windows
.venv\Scripts\activate

# Linux/macOS
source .venv/bin/activate
```

Instale as dependências principais:

```bash
pip install PyQt6 opencv-python torch torchvision mss numpy pillow scikit-image scikit-learn
```

> Observação: caso o projeto passe a ter um `requirements.txt`, prefira instalar com `pip install -r requirements.txt` para manter as versões padronizadas.

---

## Como executar

Com o ambiente virtual ativo, execute:

```bash
python main.py
```

A aplicação inicia o painel principal do VisionX Neural.

---

## Fluxo básico de uso

1. Carregar ou capturar a imagem de referência da peça.
2. Capturar a imagem de teste.
3. Comparar as regiões críticas entre gabarito e teste.
4. Avaliar métricas como similaridade, anomalia, correlação e perda visual.
5. Exibir o diagnóstico sugerido pela IA.
6. Confirmar a classificação como **OK** ou **NG**.
7. Salvar a amostra no dataset para evolução da base de conhecimento.

---

## Objetivo industrial

O VisionX Neural foi pensado para aplicações de inspeção visual em processos produtivos, especialmente onde pequenos componentes eletrônicos precisam ser avaliados com consistência.

A proposta é criar uma camada adicional de inteligência sobre o processo, permitindo:

- mais rastreabilidade visual;
- menor dependência de análise subjetiva;
- apoio ao operador ou técnico responsável;
- formação de histórico de defeitos;
- evolução contínua da base de exemplos;
- maior velocidade na validação de possíveis falhas.

---

## Status do projeto

Projeto em desenvolvimento e evolução contínua.

O repositório concentra a base do sistema VisionX Neural, incluindo interface, organização modular, estrutura de depuração e fundamentos para análise visual com IA.

---

## Autor

Desenvolvido por **Carlos Daniel**.

- GitHub: [carlosdaniel003](https://github.com/carlosdaniel003)
- Projeto: [VisionX Neural](https://github.com/carlosdaniel003/visionx-neural)
