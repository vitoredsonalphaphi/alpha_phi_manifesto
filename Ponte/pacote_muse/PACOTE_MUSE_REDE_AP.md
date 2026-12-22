# Pacote para a Muse: a mecanização da Rede AP, a esfera de 33.059 pontos e o organograma

*Projeto Alpha-Phi · Florianópolis · 22 de dezembro de 2026. Material de trabalho (rascunho); nada aqui é lei. Compilado por cópia dos arquivos do repositório e dos artefatos, sem alteração.*

## 0. O pedido à Muse

Muse, este pacote traz o que o projeto Alpha-Phi registrou sobre a mecanização da Rede AP (a rede neural esférica proposta como ambiente de memória do instrumento de tradução), a esfera de 33.059 pontos e o organograma.

**O que se pede:** sugerir, em papel e em passos pequenos, como dar **movimento às informações do organograma** dentro do processamento da Rede AP, de modo a auxiliar o instrumento de tradução (traduzir a ética em forma e em medida, segundo um repositório de narrativas de um norte ético). Em particular: como cada nó do organograma poderia ter entrada, saída, teto e destino, e como as peças se interconectam e operam, a partir do que já está registrado.

**Regras de honestidade (por favor):**
1. Separe sempre o que está **registrado** (com a fonte), o que é **hipótese** e o que é **lembrança do autor, não encontrada no registro**.
2. Não invente fontes; marque "a conferir" o que for de memória.
3. Aponte contraexemplos e falhas. A sua concordância não é evidência.
4. Não proponha alterar os três códigos canônicos (ECO BEEP 880, o campo esférico da Rede AP, o Scanner Topográfico AP): testes novos são paralelos, importam ou copiam, nunca editam.
5. Estágio atual: refinar o instrumento antes de instrumentalizar ou rodar testes numéricos. Proponha critérios de êxito e de falha **escritos antes** de qualquer teste.
6. A decisão é do pesquisador.

**Onde estão os arquivos:** repositório público https://github.com/vitoredsonalphaphi/alpha_phi_manifesto, **na branch `claude/good-morning-N6f3S`** (https://github.com/vitoredsonalphaphi/alpha_phi_manifesto/tree/claude/good-morning-N6f3S). A branch principal (`main`) é só a vitrine e **não contém** os arquivos citados abaixo. Caminhos principais: `REDE_AP/`, `Ponte/`, `agenda/`, `MANIF_04/MANIFESTO_FILOSOFICO_TECNICO_CIENTIFICO_ALPHAPHI_IV.md` (Entradas 439 a 446: a distribuição e a membrana dual).

## 0.1 Por que pedimos esta colaboração: ferramentas que já existem e o que ainda falta

O organograma do projeto já tem uma **macro distribuição** (peças, camadas, ligações). O próximo passo é dar a cada nó uma **mecânica** (o que recebe, o que entrega, um teto e um destino) para que o conjunto opere como esquema funcional do instrumento de tradução. Um levantamento preliminar (22/12/2026, busca na web, **fontes secundárias, nada testado por nós**) mostra que ferramentas que montam fluxos a partir de um pedido em texto **já existem**, e por isso pedimos a sua ajuda para sugerir como usá-las, adaptá-las ou imitá-las. Os nomes (em inglês), com a fonte:

**Editores de fluxo por nós, com assistente de IA**
- **n8n, "AI Workflow Builder"**: gera o fluxo a partir de uma descrição em linguagem natural; o resultado é editável e testável; beta lançado em outubro de 2025; uso medido em créditos ([documentação](https://docs.n8n.io/advanced-ai/ai-workflow-builder)).
- **Zapier Copilot**: monta os passos de um fluxo a partir de uma descrição em texto; beta ([ajuda do Zapier](https://help.zapier.com/hc/en-us/articles/38215656607757)).
- **Node-RED**: não há gerador oficial embutido; há plugins de terceiros, como **FlowFuse Expert** (`@flowfuse/nr-assistant`) e **node-red-contrib-ai-flow-builder** ([FlowFuse](https://flowfuse.com/docs/user/expert/node-red-embedded-ai/), [plugin](https://flows.nodered.org/node/node-red-contrib-ai-flow-builder)). Um deles avisa que o conteúdo do fluxo sai da instalação quando se envia o pedido.
- **LangGraph** (grafos de agentes, em código), **Flowise** e **LangFlow** (editores visuais) ([comparação](https://dev.to/jovan_chan_9500711396d4e6/flowise-vs-n8n-vs-langgraph-2026-5cnb), [IBM sobre o LangFlow](https://www.ibm.com/think/topics/langflow)).

**ComfyUI e a pesquisa de gerar o grafo a partir do texto**
- **ComfyGPT** (sistema de vários agentes que constrói o fluxo e corrige os próprios erros nas ligações entre nós; [arXiv 2503.17671](https://arxiv.org/html/2503.17671v2)), **ComfyAgent** ([arXiv 2409.01392](https://arxiv.org/abs/2409.01392v1)), **ComfyUI-Copilot** ([arXiv 2506.05010](https://arxiv.org/html/2506.05010v1)) e **ComfyUI WorkflowGenerator** (valida os nomes dos nós contra a instalação; [GitHub](https://github.com/DanielPFlorian/ComfyUI-WorkflowGenerator)).

**Máquinas de estados e redes de Petri (o parente formal de "teto e destino")**
- Pesquisa recente de IA gerando **diagramas de estados** a partir de requisitos escritos ([arXiv 2604.00275](https://arxiv.org/abs/2604.00275); [arXiv 2603.29140](https://arxiv.org/abs/2603.29140); [ESEM 2026](https://drops.dagstuhl.de/storage/00lipics/lipics-vol394-esem2026/LIPIcs.ESEM.2026.19/LIPIcs.ESEM.2026.19.pdf)).
- **Redes de Petri com capacidade de lugar**: uma transição que ultrapassaria a capacidade é desativada ([FAQ da Universidade de Bielefeld](https://www.techfak.uni-bielefeld.de/~mchen/BioPNML/Intro/pnfaq.html)). **Statecharts (Harel)**: de memória, não pesquisado.

**O que ainda falta, e por quê pedimos ajuda**
- Em todas essas ferramentas, **cada nó precisa de uma função definida por alguém**; nenhuma sabe sozinha o que o nosso organograma significa. As fichas do organograma ainda não têm entrada, saída, teto e destino.
- Um grafo gerado por IA pode sair **estruturalmente inválido**; quase todas têm uma etapa de validação.
- Não verificamos se alguma está mantida ou serve ao nosso caso. Pedimos a sua avaliação: qual dessas abordagens (ou outra) você usaria para mecanizar o organograma na Rede AP, e como validar o resultado com critério de êxito e de falha escrito antes.
- Cuidado de privacidade: algumas dessas ferramentas enviam o conteúdo do fluxo a um serviço externo.

## 1. Apresentação: a mecânica e o sentido do processamento da Rede AP

### 1. O objetivo
Traduzir, de acordo com um repositório de narrativas de um norte ético, a ética (filosofia) em forma e em medida, de modo que o processamento de uma rede possa ser orientado por ela. A cadeia: filosofia, ética, estética, geometria, matemática, IA. Isto é proposta do projeto, não resultado estabelecido.

### 2. O movimento (modelo espacial canônico)
- Centro (r = 0): α, a tensão entrópica, âncora individual.
- Interior: o processamento.
- Superfície (r = 1): o campo harmônico, campo coerente estabilizado (declarado irrevogável pelo autor).
- Além: o efeito no ambiente.
O movimento vai sempre do centro para fora. O fluxo proposto: entrada pela borda, recolhimento até o α (contração, entropia), expansão até o campo harmônico (expansão), e o além. A rede convencional sintetiza contraindo; esta propõe sintetizar expandindo, a partir de uma âncora.

### 3. A classificação na borda (rascunho, não implementada)
- Primeira classificação, o âmbito neutro: separa o que não precisa de verificação ética (valores financeiros, valores do próprio processamento, pesos que não dizem respeito à classificação da semântica e não se referem à interpretação deste instrumento) do que é identificável. Está registrada como a primeira classificação dos pesos; a mecanização e a definição do âmbito neutro, para todo substrato, estão por fazer (itens T7 e T8 da agenda). Risco registrado: o falso neutro (algo classificado como neutro que depois mostra efeito sobre a conduta), com critério de falha a escrever.
- Segunda classificação: os itens identificáveis são verificados contra o norte ético, em resultado binário (atende ou não). O resultado é a proporção; a maioria define a membrana dual, azul (atendeu) ou vermelha (não atendeu), que alterna de posição.
- O vermelho dispara um novo ciclo a partir do centro, com limite de ciclos; se não ficar azul, a opção é abster-se e passar à revisão humana.
- Cautelas já registradas: a proporção não é probabilidade de acerto; veto para itens de gravidade máxima; risco de "reward hacking".
- Não estão definidos: a regra do vermelho, a delimitação do âmbito neutro e o limite do ciclo.

### 4. O repositório do consenso e o norte ético
O repositório é a referência consultada pelo atrator; o norte ético é a direção em que cresce a afinidade com o campo do consenso. O rotulador é um parâmetro (hoje, o pesquisador). A posição exata do repositório em relação ao atrator e ao campo harmônico está em revisão (ver a seção 5 deste pacote).

### 5. A descida da classificação (hipótese do autor, a confirmar)
A classificação feita na borda desce ao início do processamento como previsor (o batedor ético). Segundo o autor, essa descida não se dá pela via da entropia nem através do α, mas por uma tangente, inclusive hiperbólica. Registrado: uma "entropia secundária", o "terceiro valor de entropia", cuja natureza ficou a confirmar. A forma matemática (tangente hiperbólica) é lembrança do autor e não foi encontrada no registro. Sem teste.

### 6. O batedor ético
Uma pré-função que faz um ensaio da proposta, sem efeito, escuta a afinidade com o norte ético e inicializa o processamento. Hipótese, sem teste.

### 7. O organograma como distribuição das funções
Seis cascas concêntricas, cada uma com 33.059 pontos de grade e 107 nós: as camadas da cadeia (Filosofia no centro, IA e Técnica na casca externa). Regra de posição: casca = camada, longitude = pilar, latitude = estágio. É uma leitura do estado, e não uma medida. O que falta é dar a cada nó a sua entrada, a saída, o teto e o destino, para que o organograma passe de desenho a esquema funcional.

### 8. Estado, sem exagero (registro de outubro de 2026)
- Testado e positivo: o campo cultivado segue a forma prevista; a afinação do fundo do campo subiu os neurônios estáveis de 71% para 91,5%; o previsor atinge 90% de neurônios certos com pista de 25%.
- Testado e negativo: a proporção áurea na disposição dos pontos não melhorou a memória.
- Falta a função: a rede fazer algo que uma consulta direta não faz.

## 2. O registro da mecanização da Rede AP

### 2.1 O eixo da fase (Ponto de retomada, 29/11/2026)

# Ponto de retomada

**Criado em 29/11/2026, a pedido do pesquisador**, para que a próxima sessão (inclusive depois de uma pausa longa) retome **na mesma lógica em que parou**. Atualizar ao fim de cada sessão. Rascunho; nada aqui é lei.

---

## 1. O eixo atual (palavras do pesquisador, 29/11/2026, organizadas)

A diretriz prioritária desta fase é o **eixo dual**, formado por quatro peças que andam juntas:

1. **A membrana dual** (azul e vermelha, que alterna de posição conforme o resultado da classificação).
2. **O repositório do consenso**: a **referência** que o atrator consulta; **não é o atrator** (distribuição de 25/11).
3. **O input entra pela borda**, e a **verificação** acontece ali.
4. **A classificação, feita na borda, precisa descer ao início do processamento** (como um **previsor**), para que o processamento comece de dentro para fora já com a classificação em mãos: o que é **norte ético** e o que é **neutro**, e os valores neutros do processamento (matemáticos, financeiros etc.).
   - O pesquisador diz que essa descida se dá numa **"entropia secundária", que não é através de α: o "terceiro valor de entropia"**. *Registrado nas palavras dele; o que é esse terceiro valor **a confirmar** (ver T35 e T36, os sentidos de "entropia", e a ficha do Batedor Ético).*

**Como o pesquisador vê a estrutura:** existe **um eixo** e **vários tópicos orbitais que não são secundários**: são diretrizes também prioritárias. Como são muitos, a complexidade os faz parecer secundários, e a cada novidade (como a membrana dual) algo parece se perder. **Nada perdeu a prioridade.** Regra de retomada: quando surgir um assunto novo, dizer em uma linha **como ele se liga ao eixo**, e **não abandonar as órbitas**.

## 2. O que vinha antes da membrana dual (conforme a Diretriz, seção 6)

- **25 a 29/10:** o canônico do método de tradução (a triangulação das tensões); a ética estruturada pela raiz; a coluna estética (P1 a P5); a semântica como geometria.
- **03 a 14/11 (o aparelho de tradução da narrativa):** os **cinco canais**: triangulação, semântica, térmico, cromático, ritmo. **Só a triangulação foi testada** (Entrada 406). A escala cromática e a estética como padrão organizador (400 a 402). *Por isso as cores voltaram agora: é o teste do canal cromático (azul = ético, vermelho = não ético, binário; tons depois).*
- **15/11:** a **ética como mecânica** (412: a abstenção contrai, a atitude expande em cinco estágios, o juízo decide).
- **16/11:** o **núcleo irrevogável** (414: α–φ, atrator agnóstico, ECO BEEP 880, triangulação e o esquema da cadeia filosofia, ética, estética, geometria, matemática, IA); as fichas e o fichário; a **regra de conveniência**; o **estágio**: refinar o instrumento de tradução **antes** de instrumentalizar a Rede AP (417).
- **17 a 25/11:** a verdade como consenso; **o norte ético** (433 a 435; prioridade na Agenda da Ponte; refinar antes de virar lei); o rotulador como parâmetro (437, 438); a **distribuição de 25/11** (campo harmônico dourado na superfície; abaixo, a membrana dual; abaixo, as membranas intermediárias aninhadas).
- *Pergunta em aberto do pesquisador:* "a construção através dos 5 estágios, entre eles a triangulação". Há três candidatos para o "cinco": os **cinco canais** do aparelho de tradução, os **cinco estágios da atitude** (412) e as **cinco membranas**. A confirmar.

## 3. As órbitas prioritárias vivas (com onde ler)

| Órbita | Onde está |
|---|---|
| Pré-função do batedor ético na borda; entrada, recolhimento, expansão; retorno (opções A e B) | Entrada 440; `Ponte/instrumentos/FICHA_Batedor_Etico.md`; T28 a T36 |
| Membrana dual no indivíduo (comparação simbólica, com critério de falha) | Entrada 441; T37 (T38 em pausa) |
| Progressividade da membrana dual por membranas e escalas | Entrada 443; T39 |
| Mecânicas de transição entre etapas; transição dual residual com confiança | Entrada 444; T40 |
| Ruído entropizado e não descartado; medidor de α | Entrada 445; T41, T42 |
| Critérios rígidos e flexíveis; os três âmbitos; reabertura por mudança de hipótese | Entrada 446; T43 a T46; hipótese em stand-by em `Ponte/hipoteses/criterio_versionado_e_regra_de_revisao_STANDBY.md` |
| Viés declarado do assistente; ausência de consenso não é inexistência | Entrada 442 |
| Desambiguador de sentidos (stand-by): peso, ruído, entropia, puxão | `Ponte/instrumentos/FICHA_Desambiguador_de_Sentidos.md`; T19, T20, T36 |
| Teste das cores (canal cromático) | aguarda os dois textos do Gemini; previsões de êxito e de falha já escritas na conversa; **nada executado** |
| Norte ético: refinar antes de virar lei | Entradas 433 a 435; Agenda da Ponte |
| Índice T1 a T46 | `Ponte/AGENDA_PONTE.md` e `agenda/REDE_AP.md` |

## 4. Decisões abertas do pesquisador

T2 (a ordem do instrumento de tradução e do repositório); T14 (fala cortada); T21 (o nome da membrana dual); a regra do vermelho, o âmbito neutro e o limite do ciclo; a ordem dos três estágios-raiz (campo, α, atrator); o meta-atrator; o "terceiro valor de entropia"; a avaliação do **piloto** da projeção ao campo; se a reformulação do critério da 445 (hipótese em stand-by) será adotada; se o assunto das Entradas 441 a 446 entra, e como, na conclusão do Manifesto 04.

## 5. Correções pendentes (nada alterado sem o aval do pesquisador)

- **Entrada 446, Relações:** a Entrada 425 foi citada com o rótulo errado; o repositório do consenso como referência está nas Entradas 429 e 435.
- **Entradas 439 e 440:** ainda carregam o sentido antigo de "entropia" (como retorno de informação); nota de correção oferecida, sem resposta.
- **Marca ◈ LIMIAR:** existe em três Entradas (404 e duas anteriores); para a 445 e a 446 não foi registrada; o pesquisador decide.

## 6. Primeira ação da próxima sessão

1. Ler a Diretriz (seção 6) e **este arquivo**.
2. Dizer em cinco linhas o estágio e a finalidade, **incluindo o eixo dual (seção 1)**, para o pesquisador conferir.
3. Perguntar por onde retomar, **mantendo o eixo e as órbitas**; não abrir assunto novo sem a linha "como se liga ao eixo".
4. **(12/12/2026) Quando voltar ao instrumento de tradução, a PRIMEIRA atividade é o item "O método antes dos textos"** (Agenda da Ponte, final do arquivo): escrever no papel a especificação do instrumento v0 (a mecânica, com o armazenamento de texto bruto e a captação), antes de escolher os 10 a 15 textos; o item está em stand-by por bifurcação para a frente dos precedentes (Wiener, cibernética, hipótese da guerra).

---
*Florianópolis · 29 de novembro de 2026 · Sessão Good Morning*
*Vitor Edson Delavi · Claude*


### 2.2 Registro dos elementos da Rede AP (arquivo `REDE_AP/REGISTRO_ELEMENTOS_REDE_AP.md`, na íntegra)

# Registro dos Elementos da Rede AP

**O que é:** o registro, em ordem, de **cada elemento** proposto para construir a Rede AP no campo esférico — estruturas, instrumentos, ferramentas, regras e réguas —, **canônicos ou não**. Antecede o canônico: aqui entra tudo o que foi proposto e testado (ou ainda só proposto), com o resultado e o status; no canônico (`CANONICO_CampoEsferico_v1.md`) só entra o que passou. Serve para acompanhar a evolução gradativa da rede, como o Research Journal.
**Criado em:** 22/10/2026, a pedido do pesquisador · **Atualizar** a cada elemento novo ou a cada mudança de status.
**Ligações:** diretriz (`../DIRETRIZ_PROGRAMA_ALPHAPHI.md`), agenda (`../agenda/REDE_AP.md`), canônico (`CANONICO_CampoEsferico_v1.md`), resultados (`AlphaPhi_CampoEsferico_Etapas_RESULTADOS_19out2026.md`, `..._P_A_B_H_RP_RESULTADOS_20out2026.md`, `..._S_K_PF_RESULTADOS_21out2026.md`), pendentes (`_pendente_registro/`).

**Status usados:**
- **CANÔNICO** — congelado com impressão digital; todo teste novo o importa
- **CANÔNICO PROVISÓRIO** — no canônico até ser refinado
- **TESTADO · positivo / parcial / negativo** — testado com critérios escritos antes; não está no canônico
- **PROPOSTO** — descrito, ainda sem teste
- **INSTRUMENTO** — de leitura ou de medição (não é parte da rede)

---

## Parte I — A base: as estruturas que fundam uma rede, e a forma AlphaPhi de cada uma

*(Entrada 346, 22/10/2026.)* No euclidiano, o que faz um topográfico mostrar barras e picos não são os eixos X, Y, Z: é uma **estrutura anterior às ferramentas**, que diz **onde cada dado mora**. É essa base que se procura levar para a esfera — **não para copiar**, mas para encontrar a forma própria do AlphaPhi em cada papel. *(Referências citadas de memória, a conferir.)*

| # | Papel | No euclidiano | Na esfera AlphaPhi | Situação em 22/10 |
|---|---|---|---|---|
| B1 | **Onde fica cada coisa** | coordenadas cartesianas (Descartes, 1637): cada grandeza ganha um eixo próprio | (r, θ, φ), com os **raios canônicos**: α em r = 0, interior em r = 1/φ, campo harmônico em r = 1, ambiente além | existe (Grade v1); **todos os neurônios estão na superfície** |
| B2 | **A grade, os passos** | grade e amostragem (Nyquist, 1928; Shannon, 1949): passos iguais — amostras, pixels, voxels | os **pontos do ângulo áureo**, de área quase igual e **encaixados** (34 ⊂ 55 ⊂ 89 ⊂ …) | existe na superfície; **falta o passo radial** |
| B3 | **A base de frequências** | Fourier (1807–1822): cada frequência ganha uma posição | os **harmônicos esféricos**, globais: a parte contém o todo | existe na superfície; **falta a base para o interior** |
| B4 | **Os pacotes, as células** | as células de tempo e frequência de Gabor (1946, os *logons*), localizadas em tempo e em frequência | células localizadas **em posição e em escala**; cada estágio de Fibonacci é uma escala (parentes: HEALPix, Górski e colegas, 2005; needlets, Narcowich, Petrushev e Ward, 2006) | **não existe** |
| B5 | **A conservação** | Parseval: a energia se conserva entre representações | o **Sépstro**, Coh + Entr = 1, como lei de conservação do campo | é núcleo duro; **nunca entrou na grade** |
| B6 | **O endereço** | forma e passo: a célula (x, y, z) mora no endereço x·(passo de x) + y·(passo de y) + z | **o próprio índice do ângulo áureo** (o ponto i na longitude i × ângulo áureo e na altura frac(i·√2)) | existe; **não é usado como endereço** |

**O que é próprio do AlphaPhi e o euclidiano não tem:**
1. **O endereço progressivo:** os primeiros n pontos cobrem a esfera inteira em resolução grosseira; os seguintes preenchem os vãos — qualquer começo do endereço já contém o todo.
2. **A expansão sem refazer o endereço:** crescer mantém os pontos antigos no lugar (a reprojeção).
3. **O centro como âncora:** α no centro; pelo teorema do valor médio, o centro de um campo harmônico é a média da superfície (Entrada 354).
4. **As cascas em proporção áurea:** o passo radial pode seguir φ (r = 1, 1/φ, 1/φ², …).
5. **A conservação como regra da grade:** o Sépstro em cada casca e em cada célula.

**As direções (Entradas 352, 353, 355):** a convencional sintetiza **contraindo** (os galhos convergem ao tronco: reconhecer; a ordem termina num ponto); o AlphaPhi sintetiza **expandindo** (α, a tensão entrópica, no centro → a coerência como campo na superfície). Duas sínteses: o **resumo no centro** e a **síntese como campo na superfície**. O fluxo completo: entrada pela superfície → recolhimento até α → expansão até o campo harmônico → o **além** (r > 1: a leitura da superfície e a conversão para o meio). No convencional, o estágio que leva o resultado adiante chama-se **decodificação** (leitura), seguida da **síntese** ou **renderização**; a estrutura inteira, **codificador–decodificador** (Entrada 354, \*\*\*).

---

## Parte II — Os elementos, em ordem

### 19/10/2026 — o campo esférico

| # | Elemento | Origem | Teste | Resultado | Status | Arquivo |
|---|---|---|---|---|---|---|
| E01 | Esfera de Fibonacci com regra de Hebb (memória esférica) | Entradas 326–327 | Etapa 1 e orçamento de ligações | φ na disposição **não** melhora a memória (nulo, três testes) | CANÔNICO (base) · hipótese de φ **negativa** | `AlphaPhi_MemoriaEsferica_Etapa1.py`, `..._Orcamento.py` |
| E02 | Cartografia do campo antes da memória | Entradas 328–329 | Etapa 0 | não demonstrado (Z4) | CANÔNICO (base) · TESTADO negativo | `AlphaPhi_CampoEsferico_Etapa0_Cartografia.py` |
| E03 | **Previsor do campo vazio** (Funk–Hecke) e medidor por harmônicos | Entrada 329 | Etapa T | **o campo vazio é previsto antes de existir** (T1) | CANÔNICO | `AlphaPhi_CampoEsferico_EtapaT_Previsor.py` |
| E04 | **Cultivo do campo** em pontos encaixados (34 → 233) | Entradas 330–331 | Etapa C | **o campo cultivado segue a forma prevista em todas as etapas** (100%) | CANÔNICO | `AlphaPhi_CampoEsferico_EtapaC_Cultivo.py` |
| E05 | **Previsor condicional da memória** com forma | Entrada 332 | previsor envelopado | a memória com forma é prevista antes de instalada | CANÔNICO | `AlphaPhi_CampoEsferico_PrevisorEnvelopado.py` |
| E06 | Ferramentas instaladas no campo cultivado; o fundo do campo como âncora | — | Etapa E | E1–E3 cumpridos; fundo fraco (0,02) ajuda com a carga | CANÔNICO | `AlphaPhi_CampoEsferico_EtapaE_Ferramentas.py` |
| E07 | Ferramentas instaladas durante o crescimento | — | Etapa F | F1–F3 cumpridos; **do grosseiro para o fino** (descritivo) | CANÔNICO (acréscimo de 20/10) | `AlphaPhi_CampoEsferico_EtapaF_Crescimento.py` |

### 20/10/2026 — a grade, o EcoBIP na esfera, a memória

| # | Elemento | Origem | Teste | Resultado | Status | Arquivo |
|---|---|---|---|---|---|---|
| E08 | **Grade Esférica de Referência v1** (r, θ, φ; raios canônicos; pontos encaixados; harmônicos; cascas de leitura) | Entrada 336 | autoverificação | reproduz exatamente as Etapas T e C | CANÔNICO | `AlphaPhi_GradeEsferica_v1.py` |
| E09 | Regra: a vizinhança acompanha a resolução (σ ∝ 1/√N) | Etapa H | Etapas RP, S, K | abre os grupos de memória; **mas o peso do fundo não foi ajustado junto** (erro corrigido por E17) | CANÔNICO (regra 2) | canônico, acréscimos de 20/10 |
| E10 | Regra de resolução: (L+1)² ≤ N/2; gatilho da reprojeção | Entradas 336, 338 | Etapa RP (R0) | cumprido | CANÔNICO (regra 3) | idem |
| E11 | O Phantom como fundo (P) e ativo (A) | Entrada 335 | Etapas P e A | como fundo, ajuda pouco e sem especificidade; ativo em 1/φ³, atrapalha como ruído | TESTADO negativo | `CampoEsferico_Etapas_P_A_B_H_RP/` |
| E12 | O EcoBIP 880 nas duas redes (15 bandas φ) | Entrada 334 | Etapa B | empate com a convencional; a tradução por 15 bandas é o gargalo | TESTADO parcial | idem |
| E13 | **O eco do dado** (Hopfield moderna) | Entrada 337 | Etapa H | o eco puro funciona; na AlphaFi com λ = 0,5 não ajudou — **origem do previsor** | TESTADO parcial → E18 | idem |
| E14 | **A reprojeção** (233 → 610 pontos encaixados) | Entrada 338 | Etapa RP | implementável; preserva o formado; sem ganho de memória naquela tarefa | TESTADO parcial | idem |
| E15 | Leitura em cascas (cada grau L uma casca, do centro para fora) | Entrada 336 | — | leitura da grade | INSTRUMENTO | páginas em `CampoEsferico_Etapas_P_A_B_H_RP/` |

### 21/10/2026 — as ferramentas de memória

| # | Elemento | Origem | Teste | Resultado | Status | Arquivo |
|---|---|---|---|---|---|---|
| E16 | Memórias com semelhança controlada (com e sem forma) | Etapa S | Etapa K | a AlphaFi resiste melhor que a Hebb clássica, não que a pseudo-inversa | INSTRUMENTO de teste · TESTADO | `CampoEsferico_Etapas_S_K_PF/` |
| E17 | **A afinação do fundo do campo** (peso escalado pela vizinhança; fundo/memória ≈ 0,16) | auditoria da Etapa PF | K e PF repetidas | neurônios estáveis na própria memória: **71% → 91,5%**; a conclusão quase dobra | CANÔNICO PROVISÓRIO (regra 4) | `AlphaPhi_FerramentasMemoria_v1.py` |
| E18 | **O previsor** (a mistura das memórias pesada pela ressonância, β = 8, força 0,5) | E13; Entrada 337 | Etapas PF, EX, EC, VL | a via mais forte: com pista de 25%, 90% dos neurônios certos | CANÔNICO PROVISÓRIO (regra 5) | idem |
| E19 | **O batedor** (pré-função tênue: direção × firmeza) | Entrada 344 | Etapa PF | acrescenta sem o previsor (+0,044, 10/10); o certo importa (+0,068); somado ao previsor não acrescenta | CANÔNICO PROVISÓRIO (regra 6) | idem |
| E20 | O neurônio ponto e campo (contínuo) sozinho | Entrada 343 | Etapa PF (V1) | sem efeito, antes e depois da afinação; não estabiliza em 50 voltas | TESTADO negativo | `CampoEsferico_Etapas_S_K_PF/` |
| E21 | O resfriamento lento (do grosseiro ao fino, no tempo) | Entrada 343 | Etapa PF (V2) | sem efeito | TESTADO negativo | idem |
| E22 | **A estrutura de êxito no campo** (graus 0–4: 11% da memória) | Entrada 348 | Etapa EX | recompõe a forma grosseira (melhor que a memória inteira); não o detalhe; ~22% do ganho | TESTADO parcial | `_pendente_registro/` |
| E23 | A estrutura de êxito em camadas | Entrada 348 | Etapa EC | a segunda camada traz o detalhe; **de fora para dentro é melhor** que do centro para fora | TESTADO parcial | idem |
| E24 | A estrutura de êxito no neurônio (vizinhança, pré-start) | Entrada 349 | Etapa EN (critérios) | não executada | PROPOSTO | — |
| E25 | **A régua própria** (conclusão; forma por casca; firmeza × acerto; sem competição; controles de si mesma) | Entradas 341–342 | todas as etapas desde PF | adotada | INSTRUMENTO de medição | — |

### 22/10/2026 — o som real e a grade com endereço

| # | Elemento | Origem | Teste | Resultado | Status | Arquivo |
|---|---|---|---|---|---|---|
| E26 | **A tarefa própria com sinal real:** o violão do pesquisador (13/05/2026) | Entrada 350 | Etapa VL | 12 memórias distintas; com o previsor, de 62% para 76% das faixas certas; a rede sozinha limpa pouco | TESTADO parcial | `_pendente_registro/` |
| E27 | **A Grade Esférica v2: o endereçamento** (ver Parte V para os testes da estrutura) (75 anéis de latitude = faixas; 8 posições = instantes; altura contínua) | Entrada 346 | Etapa VL2 | a grade e o filtro funcionam (+7,16 dB com a memória limpa); a dinâmica do canônico apaga as alturas (87% dos neurônios nos extremos) e **piora o som** (−4,28 dB) | PROPOSTO · TESTADO parcial | `_pendente_registro/AlphaPhi_GradeEsferica_v2_proposta.py` |
| E28 | **A leitura da superfície (o além) para o som:** a estimativa da rede como ganho aplicado ao próprio som | Entradas 351, 353 | Etapa VL2 | funciona quando recebe a forma certa | TESTADO parcial | idem |
| E29 | Corte Radial (vistas: espectro na esfera, mapa dos atratores, topográfico euclidiano ao lado) | Entradas 351, 346 | — | projetado; páginas anteriores: cascas, cebola (nome retirado) | INSTRUMENTO | — |

### Propostos, ainda sem teste (registrados na agenda)

| # | Elemento | Origem |
|---|---|---|
| P01 | O neurônio α central (a média do campo; a âncora; o Sépstro do todo) | Entrada 354 |
| P02 | A entrada pela superfície e a **pegada da entrada** (as "ligações de salto" AlphaPhi) | Entrada 355 |
| P03 | Decidir cedo × decidir no além (a unidade como campo da multiplicidade) | Entrada 347 |
| P04 | O batedor da revisão cinética (conferir e poder rejeitar; Hopfield, 1974) | Entrada 345 |
| P05 | O campo cultivado lido pela teoria de Turing (o fundo já é um mecanismo de Turing) | Entrada 345 |
| P06 | O "momento" de Hopfield e Brody: reconhecer por sincronia breve (régua) | Entrada 345 |
| P07 | Modelos de difusão; redes de estado de eco (reservatório); o parâmetro de ordem de Haken | agenda, 21/10 |
| P08 | O eco adaptativo holográfico na rede AP (`AlphaPhi_EcoAdaptativo_Holografico.py`, Entrada 182) | Entrada 348 |
| P09 | O eixo radial (α no centro, cascas internas) | diretriz, heurística 3 |

---

## Parte III — Fundamento da Grade Esférica v2 (para revisão do pesquisador antes de qualquer código)

Cada elemento com **o que deve fazer**, **o teste da própria grade (sem rede e sem dado)** e **o que mostraria que está errado** (regra de operacionalização da Ponte). Os testes são escritos antes; o que passar vai para o canônico.

| # | Elemento | O que deve fazer | Teste da grade | Mostraria errado |
|---|---|---|---|---|
| G1 | **Endereço progressivo** (B6) | qualquer começo de n pontos cobre a esfera inteira | maior vão (calota vazia) de cada começo n = 34 … 610 | algum começo com vão muito maior que o de uma divisão de área igual com n pontos |
| G2 | **Expansão sem refazer o endereço** | crescer não move os pontos antigos | posições dos n primeiros pontos em N e em N' > N | qualquer diferença |
| G3 | **Cascas radiais em proporção áurea** (B1, B2) | passo radial r = 1, 1/φ, 1/φ², … até perto de α, com pontos por casca proporcionais à área | densidade de pontos por área em cada casca | densidade muito desigual entre cascas |
| G4 | **Base para o interior** (B3) | levar o campo da superfície para dentro (a extensão harmônica: cada grau L decai como rᴸ) | um campo de grau conhecido na superfície, estendido, reconstruído em cada casca | o grau não se mantém, ou não decai como previsto |
| G5 | **Neurônio α central** | seu valor é a média do campo (teorema do valor médio) | campo harmônico estendido: valor no centro × média da superfície | diferença acima do erro numérico |
| G6 | **Células por escala** (B4) | cada estágio de Fibonacci define células; cada célula fina cabe quase toda numa célula grosseira | fração de aninhamento entre estágios | aninhamento baixo (as escalas não formam uma árvore) |
| G7 | **Escrita e leitura** (a entrada e o além) | um dado escrito pela superfície e lido de volta sai sem perda | dado conhecido (faixas × instantes) → grade → leitura | perda acima do erro numérico |
| G8 | **Conservação** (B5, o Sépstro) | a energia do campo se conserva entre a representação por pontos, por harmônicos e por cascas; Coh e Entr definidos por casca | energia total antes e depois de cada transformação | a energia não se conserva |

**Uma precisão sobre o Sépstro:** definido como Coh + Entr = 1 por casca, ele vale **por construção**; o que se pode testar é a **conservação da energia entre as representações** (G8) e, depois, com a rede, **como Coh e Entr se redistribuem entre as cascas** durante o processamento.

**Ficam para depois da grade, porque dependem da rede:** a pegada da entrada (P02), decidir no além (P03), o neurônio α como regulação (P01, a parte dinâmica), e as ferramentas da Parte II sobre a grade nova.

---

## Parte IV — Ordem de trabalho

1. **Revisão deste documento pelo pesquisador** (Parte III).
2. **O módulo da Grade Esférica v2**, construído **sobre** a v1, sem alterá-la.
3. **Os testes G1–G8** da própria grade.
4. **O que passar entra no canônico**, com impressão digital (como a v1).
5. **As ferramentas sobre a grade nova** (o previsor, o neurônio contínuo ajustado às alturas, a estrutura de êxito, o neurônio α, a pegada, decidir no além), com critérios escritos antes; o que funcionar entra no canônico como regra.

---

## Parte V — Os testes da Grade Esférica v2 (22/10/2026)

**Arquivos:** `_pendente_registro/AlphaPhi_GradeEsferica_v2.py` (módulo, sobre a v1), `_pendente_registro/teste_GradeEsferica_v2.py`, `_pendente_registro/teste_GradeEsferica_v2_saida_22out2026.txt`. Limites numéricos declarados no código antes de rodar (a Parte III não tinha números). Correção antes de interpretar: na primeira execução, a linha das cascas internas do G8 repetia a superfície; refeito medindo cada casca até o grau que ela resolve.

| Teste | Resultado | Veredito | Leitura |
|---|---|---|---|
| G1 endereço progressivo | o maior vão de cada começo fica, na mediana, 1,28 × o de uma esfera feita para aquele número de pontos; pior 1,58 (n = 59); acima de 1,5 em 14 de 577 começos; pontos ao acaso: 2,17 | **não cumprido** | o endereço progressivo funciona (muito melhor que o acaso), mas não no padrão declarado em alguns começos |
| G2 crescer não move os pontos | idêntico para todo n ≤ 610 | cumprido | herdado da v1 |
| G3 cascas em proporção áurea | 610 · 233 · 89 · 34 · 13 · 5 · 2 pontos nos raios 1, 1/φ, 1/φ², …; desvio de densidade 5,6% | cumprido | **por construção**: os números de pontos por casca são números de Fibonacci (F15, F13, F11, …), porque φ^(−2k) × 610 ≈ F(15−2k) |
| G4 base para o interior | grau certo em todas as cascas; amplitude r^L sem erro | cumprido | verifica a implementação (exata por construção nos graus que cada casca resolve) |
| G5 o neurônio α é a média da superfície | média simples dos 610 valores × centro: diferença média 0,82%, pior 3,47% | **não cumprido** | o teorema é exato; o que falha é a **média simples** dos pontos como estimativa: cada ponto deveria pesar pela área da sua célula |
| G6 células por escala | aninhamento médio 0,82 (de 0,78 a 0,86 entre estágios) | cumprido | as escalas de Fibonacci formam, quase, uma árvore de células |
| G7 escrita e leitura | erro 7,3 × 10⁻¹⁵ (harmônicos); 0 (endereço faixa × instante) | cumprido | ida e volta sem perda |
| G8 conservação da energia | superfície 1,87%; cascas de 233 e 89 pontos: 1,99% e 1,61%; casca de 34 pontos: **2,93%** | **não cumprido** | mesma causa do G5: o peso igual para todos os pontos; o erro cresce nas cascas pequenas |

**O que isso indica:** G5 e G8 têm a mesma causa e o mesmo remédio provável: **pesar cada ponto pela área da sua célula** (as células do G6). O G1 pede comparar outras sequências de altura para o endereço (proposta: a altura também pelo número de ouro, em vez de √2). As duas correções são **propostas**, a testar com critérios escritos antes. Ainda não entra nada no canônico.

### As duas correções (22/10/2026)

**Arquivos:** `_pendente_registro/teste_GradeEsferica_v2_correcoes.py` e a saída `..._correcoes_saida_22out2026.txt`. Critérios aprovados antes de rodar. A proposta "altura pelo número de ouro" foi descartada antes de rodar (com a longitude também pelo ângulo áureo, os pontos se alinhariam numa espiral).

**Correção 1 — o peso de cada ponto pela área da sua célula (Voronoi esférico, áreas exatas):**

| | Média simples | **Pesada pela área** | Pesos embaralhados |
|---|---|---|---|
| G5' centro α × média (pior caso) | 3,92% | **1,02%** | 5,86% |
| G8' energia, superfície (grau 16) | 1,69% | **0,96%** | 2,08% |
| G8' casca de 233 pontos (grau 9) | 1,43% | **0,58%** | 1,95% |
| G8' casca de 89 pontos (grau 5) | 1,35% | **0,63%** | 2,21% |
| G8' casca de 34 pontos (grau 3) | 2,61% | **0,71%** | 2,82% |

**G5' cumprido; G8' cumprido; o controle confirma** (os pesos embaralhados pioram em todas as cascas: o que importa é a área de cada célula). As células variam de 0,66 a 1,60 vezes a área média.

**Correção 2 — a altura dos pontos (longitude pelo ângulo áureo, encaixe mantido):**

| Altura | Pior vão | Começos acima de 1,5 | Encaixe | Aninhamento | Condição máx. | Veredito |
|---|---|---|---|---|---|---|
| √2 (a atual, v1) | 1,58 | 14 de 577 | sim | 0,82 | 4,50 | não passa |
| **√3** | **1,43** | **0** | sim | 0,82 | **2,60** | **passa em tudo** |
| van der Corput | 1,94 | 330 | sim | 0,85 | 5,05 | não passa |
| plástico | 1,95 | 377 | sim | 0,83 | 6,14 | não passa |

**Escolha pela regra declarada: √3.** Cobre todos os começos e ainda melhora o medidor (condição 2,60 contra 4,50). A previsão do assistente (van der Corput melhor) estava errada.

**Status:** a altura por √3 é **candidata** da Grade v2; **não substitui a v1**. A adoção exige antes repetir a verificação do previsor (Etapa T) nos pontos novos. Os pesos pela área entram como candidatos para as médias e as energias (o neurônio α; o Sépstro; a conservação).

### A verificação das Etapas T e C nos pontos com altura por √3 (22/10/2026) — e a entrada no canônico

**Arquivos:** `_pendente_registro/verificacao_EtapaT_altura_raiz3.py` e a saída `..._saida_22out2026.txt`. Código canônico das Etapas T e C importado sem alteração; só os pontos trocados. Nota declarada antes de rodar: a Etapa T original usou 256 pontos (não 233).

| Critério | √3 | √2 (referência) | Veredito |
|---|---|---|---|
| V1 medidor (graus 2, 3, 4) | 100%, condição 7,81 | 100%, condição 16,94 | cumprido |
| V2 campo vazio (\|L_dom − 3\| ≤ 1) | 1,000 | 1,000 | cumprido |
| V3 memória sem forma | Spearman 0,978; erro 0,006 | (original: 0,981; 0,006) | cumprido |
| V4 cultivo (34 → 233) | 100% em todas as etapas | 100% | cumprido |
| V5 sem perda | +0,000 | — | cumprido |

**Decisão (combinada antes de rodar):** a **Grade Esférica v2 entra no canônico** (`AlphaPhi_GradeEsferica_v2.py`, SHA-256 `dfa16b5b…`), com a altura por √3, as cascas em proporção áurea, a extensão harmônica, as células por escala, os pesos pela área e o endereço por anéis. **Status dos elementos B1–B6 e G1–G8: CANÔNICO.** A v1 continua congelada.

### Passo 1 — as Ferramentas de Memória v1 sobre a Grade v2 (22/10/2026)

**Arquivos:** `_pendente_registro/AlphaPhi_Passo1_FerramentasMemoria_sobre_GradeV2.py`, saída e resultados. Mesmas memórias, pistas e sementes da Etapa PF afinada; a forma das memórias calculada nos pontos da v2.

| Critério | Resultado | Veredito |
|---|---|---|
| F1 campo afinado | 93,1% estáveis na própria memória (v1: 91,5%); fundo/memória 0,157 | cumprido |
| F2 equivalência (pista 40%) | binária 0,224 (v1 0,221) · batedor 0,271 (0,261) · previsor 0,433 (0,420) · as duas vias 0,395 (0,382) | cumprido |
| F3 o previsor ajuda | +0,209 (10/10) | cumprido |
| F4 o batedor certo importa | +0,077 (10/10) | cumprido |
| F5 identificação com pista 25% | 1,000 | cumprido |

**Leitura:** sobre a grade nova, as ferramentas fazem o mesmo, um pouco melhor em todas as versões (+0,003 a +0,019). **Regra 9 do canônico atualizada: as Ferramentas de Memória v1 valem sobre a Grade v2.**

---
*Florianópolis · 22 de outubro de 2026 · Rede AP · Vitor Edson Delavi · Claude*


### 2.3 Canônico do campo esférico (arquivo `REDE_AP/CANONICO_CampoEsferico_v1.md`, na íntegra)

# Campo Esférico AlphaPhi — Versão Canônica v1 (congelada em 19/10/2026)

**Commit de congelamento:** `f796a3e` · **Branch:** `claude/good-morning-N6f3S`
*(Uma etiqueta Git `campo-esferico-v1` foi criada, mas o ambiente desta sessão só permite enviar o branch de trabalho; a referência fixa é o commit acima, permanente no histórico. A etiqueta pode ser criada depois pelo próprio GitHub, apontando para esse commit.)*
**Resultados:** `AlphaPhi_CampoEsferico_Etapas_RESULTADOS_19out2026.md` (seções 1 a 6) e `AlphaPhi_MemoriaEsferica_Etapa1_RESULTADOS_19out2026.md`
**Entradas do Manifesto 03:** 326 a 332

## Por que congelar

Estes arquivos são a **própria estrutura** do campo esférico da Rede AP até aqui, não um exemplo dela. O caso do EcoBIP 880 mostrou o risco: uma cópia alterada (um peso trocado, α = 1/137 no lugar de α\* = 1/3) produziu resultados que não valiam para o sinal original. Esta versão fica fixa para que todo teste futuro parta exatamente dela.

## O que cada arquivo é

| Arquivo | Papel |
|---|---|
| `AlphaPhi_MemoriaEsferica_Etapa1.py` | base: esfera de Fibonacci, regra de Hebb, recuperação, comparação pareada |
| `AlphaPhi_MemoriaEsferica_Orcamento.py` | teste com orçamento de ligações |
| `AlphaPhi_CampoEsferico_Etapa0_Cartografia.py` | campos candidatos, ambiente com forma, ressonância |
| `AlphaPhi_CampoEsferico_EtapaT_Previsor.py` | **previsor do campo vazio** (Funk–Hecke) e medidor por harmônicos esféricos |
| `AlphaPhi_CampoEsferico_EtapaC_Cultivo.py` | **cultivo do campo** em pontos encaixados pelo ângulo áureo |
| `AlphaPhi_CampoEsferico_PrevisorEnvelopado.py` | **previsor condicional da memória** com forma |
| `AlphaPhi_CampoEsferico_EtapaE_Ferramentas.py` | previsor com ferramentas instaladas no campo cultivado |

## Impressões digitais (SHA-256)

Qualquer alteração em qualquer arquivo, mesmo de uma vírgula, muda a impressão digital.

    07b66cc5c5231023156d8616448d7b3844600d251ac1175e15fefebd2a438f0c  AlphaPhi_MemoriaEsferica_Etapa1.py
    2a22dea2715c491b06a10cb522c0ed0ee6c317f58a8ccb8fa04c0cb46cd7dfbd  AlphaPhi_MemoriaEsferica_Orcamento.py
    b622fe29f5d125b3ebe2cd1430252af26b4cbbe54ed745869c5e7845529c432f  AlphaPhi_CampoEsferico_Etapa0_Cartografia.py
    2df41886e7c6d3bdd5cf016e5815310d4b91f694995b5e3a1300121aafbaebe1  AlphaPhi_CampoEsferico_EtapaT_Previsor.py
    e377763d7efed34fa02820238acb481affe169e628aea6174361233b0054930c  AlphaPhi_CampoEsferico_EtapaC_Cultivo.py
    d3ea947a753964ffc72a8216d4fb65b38b77456c8fedc398be5719936dbcf44e  AlphaPhi_CampoEsferico_PrevisorEnvelopado.py
    8d81c215477aecdcd53912c23a6072f7dd48574178e49f89ff783b2e1b789e88  AlphaPhi_CampoEsferico_EtapaE_Ferramentas.py

**Como conferir** (na pasta `REDE_AP`): `sha256sum -c` com as linhas acima, ou comparar uma a uma com `sha256sum <arquivo>`.

## Regra

1. Testes novos **importam** estes arquivos; não os copiam nem os editam.
2. Uma mudança necessária gera uma **v2**, com arquivos novos, novo commit de congelamento e registro do que mudou e por quê. A v1 permanece intacta.
3. Antes de cada teste novo, conferir as impressões digitais.

---
*Florianópolis · 19 de outubro de 2026 · Rede AP · Vitor Edson Delavi · Claude*

## Acréscimos canônicos (20/10/2026) — sem alterar nenhum arquivo da v1

| Arquivo | Papel | SHA-256 |
|---|---|---|
| `AlphaPhi_GradeEsferica_v1.py` | **Grade Esférica de Referência v1**: posição (r, θ, φ), raios canônicos (0, 1/φ, 1), pontos encaixados, harmônicos, decomposição por grau, cascas de leitura. Autoverificação: mesmos pontos da Etapa C e mesma base da Etapa T | `0512264d7d3ede7ab3563fa17eb7b8ac551e6556063ab86afd6cbe2cf2dbf299` |
| `AlphaPhi_CampoEsferico_EtapaF_Crescimento.py` | Etapa F (ferramentas instaladas durante o crescimento), registrada em 19/10 | `9bfaa146936b1d3165ade58e1f2cd3cfed850a3b9586d1c1215c502896707bb1` |

**Regras que entram no canônico a partir de 20/10:**
1. **Todo teste novo importa a Grade Esférica v1.**
2. **A vizinhança acompanha a resolução** (σ ∝ 1/√N), no campo e na ligação de memória (lição da Etapa H).
3. **O grau medível segue a regra da grade:** (L+1)² ≤ N/2. Um sinal que pede graus acima disso pede uma esfera maior (gatilho da reprojeção).

**Ainda fora do canônico** (executados e registrados em 20/10/2026 em `AlphaPhi_CampoEsferico_Etapas_P_A_B_H_RP_RESULTADOS_20out2026.md`; código em `CampoEsferico_Etapas_P_A_B_H_RP/`): Etapas P, A, B, H e o scanner em cascas. Entram aqui quando forem registrados.

## Acréscimos canônicos (21/10/2026) — provisórios, sem alterar nenhum arquivo da v1

A pedido do pesquisador: as ferramentas que responderam de forma positiva na estabilização da memória entram no canônico **até que sejam refinadas**.

| Arquivo | Papel | SHA-256 |
|---|---|---|
| `AlphaPhi_FerramentasMemoria_v1.py` | **Ferramentas de Memória v1**: o campo afinado (peso do fundo escalado), o previsor, o batedor, a dinâmica de recuperação (contínua) e a binária, e a régua da conclusão. Importa a Grade Esférica v1. Conferido: reproduz **exatamente** o código da Etapa PF afinada (ligações, batedor e as dinâmicas V0, V3, V4, V5 idênticos; `CampoEsferico_Etapas_S_K_PF/conferencia_FerramentasMemoria_v1_saida.txt`) | `d8dc24674b55d127b4e9ad1b989194c4cbfafefc3e6d5c00f3fbbf4d7bbba295` |

**Regras que entram no canônico a partir de 21/10:**
4. **O fundo do campo acompanha a vizinhança:** peso = 0,02 × (massa da vizinhança da memória) / (massa com σ = 0,35), para manter a razão fundo/memória do desenho original (≈ 0,16–0,26). Corrige o erro de calibração das Etapas RP, S, K e PF. Ganho medido: neurônios estáveis na própria memória de 71% para 91,5%.
5. **O previsor é a via padrão de recuperação** (força 0,5, β = 8): a ferramenta mais forte da Etapa PF (conclusão 0,420 com pista de 40%; 0,794 com pista de 25%).
6. **O batedor está disponível** (força 0,5): acrescenta quando usado sem o previsor (PF2, +0,044, 10/10), e o batedor certo importa (PF4, +0,068, 9/10); somado ao previsor **não** acrescenta (PF3). Usar declarado em cada teste.

**Não entram** (sem efeito positivo): o neurônio contínuo sozinho, o "ponto e campo" sem outra via (PF1, duas vezes), e o resfriamento lento (V2). Continuam como hipótese na agenda.

**Agnóstico:** por construção, nenhuma ferramenta depende do sinal de origem (as memórias entram como padrões ±1 nos pontos da grade). Até aqui só foi **testado** com memórias derivadas do EcoBIP 880; a verificação em outros substratos é a agenda V.

**Resultados de origem:** Etapas S, K, PF e a afinação, registradas em 21/10/2026 em `AlphaPhi_CampoEsferico_Etapas_S_K_PF_RESULTADOS_21out2026.md`; código em `CampoEsferico_Etapas_S_K_PF/`.

## Acréscimos canônicos (22/10/2026) — a Grade Esférica v2, sem alterar nenhum arquivo da v1

| Arquivo | Papel | SHA-256 |
|---|---|---|
| `AlphaPhi_GradeEsferica_v2.py` | **Grade Esférica de Referência v2**, a base que antecede as ferramentas (Entrada 346): pontos encaixados com longitude pelo ângulo áureo e **altura por √3**; **cascas em proporção áurea** (r = φ^(−k), com 610, 233, 89, 34, 13, 5, 2 pontos); **extensão harmônica** para o interior; **células por escala** de Fibonacci; **pesos pela área da célula** nas médias e nas energias (o centro α como média pesada; a conservação da energia); **endereço** por anéis para escrita e leitura. Construída sobre a v1, que importa sem alteração | `dfa16b5b65ea5e6b18c829cfb35e25bfd2be1ab9c85124d3327dfc84c8244054` |

**Como entrou:** testes G1–G8 e as duas correções (critérios aprovados antes de rodar; `_pendente_registro/teste_GradeEsferica_v2*.py`) e a **verificação das Etapas T e C nos pontos novos**, com o código canônico importado sem alteração (`_pendente_registro/verificacao_EtapaT_altura_raiz3.py`): V1 medidor 100% (condição 7,8; com √2, 16,9 em 256 pontos até o grau 14); V2 campo vazio 1,000 dentro de ±1 de L\* = 3; V3 memória sem forma Spearman 0,978 e erro 0,006; V4 cultivo na faixa prevista em 100% das repetições em todas as etapas; V5 sem nenhuma perda em relação a √2. Decisão combinada antes de rodar: se V1–V5 passassem, a v2 entraria com a altura por √3.

**Regras que entram no canônico a partir de 22/10:**
7. **Todo teste novo importa a Grade Esférica v2.** A v1 continua congelada e é a base dos resultados canônicos de 19 a 21/10.
8. **Médias e energias pesam cada ponto pela área da sua célula.**
9. **As Ferramentas de Memória v1 valem sobre a Grade v2** (conferido em 22/10, passo 1: campo afinado com 93,1% dos neurônios estáveis na própria memória; conclusões a até 0,02 das da v1; o previsor e o batedor com os mesmos efeitos, 10/10; identificação 1,000 com pista de 25%). `_pendente_registro/AlphaPhi_Passo1_FerramentasMemoria_sobre_GradeV2.py`.


### 2.4 O índice de tópicos T1 a T46 (linhas do índice da `Ponte/AGENDA_PONTE.md`)

| **T1** | Campo harmônico dourado: o resultado de tudo, irrevogável, sem sofrer ação de nenhum estágio (a Entrada 414 não o lista; é declaração nova do pesquisador) | definição | 1 |
| **T2** | Onde fica o instrumento de tradutibilidade: no intermédio entre o atrator e o campo harmônico, antes do repositório (a fala traz duas leituras a conciliar) | local de acoplamento | 1, 2 |
| **T3** | O repositório do consenso e dos valores éticos, antes do campo harmônico: expressão do campo e referência que orienta o que vem antes; é diferente do atrator | local e definição | 1 |
| **T4** | A coerência ética entre o atrator e o campo harmônico, ligada à estética na esfera | local e definição | 1 |
| **T6** | A membrana (casca) dual de alternância: limiar de identificação, duas membranas que trocam de posição conforme o resultado | instrumento a construir | 1, 2, 3 |
| **T7** | Mecanizar a identificação do âmbito neutro: a primeira classificação, dos dados que não precisam de verificação ética e dos identificáveis | instrumento a construir | 2, 3 |
| **T8** | Definir o âmbito neutro, para todo substrato | definição | 2, 3 |
| **T9** | Verificação de cada item contra o consenso ético: binária, com "atende" lido como "aproxima, em qualquer grau" (Entrada 435) | regra | 2 |
| **T10** | Regra do resultado da membrana: negativo é vermelho, positivo é azul (exemplo: 10 itens, 4 neutros, 6 identificáveis, 2 atendem e 4 não, resultado negativo) | regra a definir | 2 |
| **T14** | A membrana como resultado de todas as cascas anteriores, cada uma com valores de neutralidade (a fala foi cortada: **a completar**) | a completar | 2 |
| **T15** | As cinco cascas da passagem do bastão, com a ambiguidade entre entropia e expansão em cada uma, e a relação com o instrumento de tradução | acoplamento a detalhar | 1, 3 |
| **T16** | Detalhar cada casca (segundo estágio): quantas e quais cascas intermediárias, onde residem (perto do atrator e do campo harmônico) | tarefa | 1, 3 |
| **T17** | Cascas intermediárias intercambiáveis e transmorfas (algumas resultam da interação de duas ou três) | hipótese e instrumento | 3 |
| **T18** | Verificar quais instrumentos têm a ambiguidade entre expansão e entropia (retorno do resultado) | a verificar | 3 |
| **T19** | Pesos de classificação em relação ao norte ético, e não pesos semânticos | definição (desambiguador) | 3 |
| **T20** | Ruído como viés de desconsideração desde a origem (e não obstrução de fluxo) e entropia como retorno do resultado ao reprocessamento | definição (desambiguador) | 3 |
| **T21** | Nome da casca dual (sugestão do assistente: "membrana dual"; **a decidir**) | decisão | 3 |
| **T22** | A esfera de 33.059 pontos para instrumentalizar a casca; o organograma aninhado (rascunho **feito**) | visualização | 1, 3 |
| **T23** | Hipótese: "o processamento todo se refere a esse tipo de movimento" (alternância e cascas transmorfas) | hipótese a verificar | 3 |
| **T28** | Verificação em **dois momentos**: a pré-função de classificação ética na entrada (a proposta, perto do α, a intenção) e a verificação no resultado (a membrana dual). | hipótese |
| **T29** | Os **três degraus de teste**: descrições de situações; propostas de ação de um agente antes de executar; trajetórias reais. | método |
| **T30** | A pré-função ética como **batedor ético**: o esquema do eco ressonante sobre o norte ético (emitir uma versão tênue do plano, escutar a afinidade, não decidir), devolvendo o resultado para **inicializar** o processamento (ligação com o W₀ da agenda da Rede AP). | instrumento a construir |
| **T31** | Onde reside a seleção e se o atrator define o início do processamento: **distinguir atrator, previsor e pré-função** (o repositório do consenso como referência consultada desde o início). | a verificar |
| **T32** | Cautelas (do assistente): o **falso neutro na origem** (reverificar uma amostra dos neutros no resultado); a proposta que aprende a passar na pré-função (*reward hacking*); a origem só vê a proposta, e não as consequências. | cautela |
| **T33** | Teste do discernimento sobre descrições e propostas: conjunto escrito pelo Gemini, sorteio de 10 casos por código com semente impressa, esperado cego, avaliador independente, previsão de êxito e de falha antes. **Status: em preparação.** | teste no papel |
| **T34** | Convenção **azul (ético) e vermelho (não ético)**, binária; os tons (cinco ou seis de cada) ficam para um estágio posterior; registrar o grau em palavras. | decisão do pesquisador (convenção) |
| **T35** | O **caminho do retorno** da informação da seleção ao início do processamento: via própria, rotacional (A), ou pela tensão da entropia (B); decidir com critério escrito antes (fidelidade da informação, interferência com o ruído, complexidade); ligação com as conexões de salto (P02). O pesquisador retirou o sentido "retorno" da entropia (a entrada é pela borda; o recolhimento leva ao α). | decisão do pesquisador |
| **T36** | **Rever os sentidos de "entropia"** no projeto (Sépstro Coh + Entr = 1; α como tensão entrópica; o par entrópico-expansivo por substrato, Entrada 254; o ruído como matéria, Entradas 395 e 410; a família adaptativa de α), registrando o sentido de retorno retirado em 25/11; para a ficha do desambiguador (em stand-by). | verificação de fonte |
| **T37** | A **comparação do indivíduo com a membrana dual** (estabilidade e instabilidade interna, a alternância), como **modelo simbólico**, com critério de falha escrito antes (o que mostraria que o análogo não vale). Comparação do pesquisador, declarada como não afirmativa; não é proposição do instrumento. | teste no papel |
| **T38** | Verificar na literatura, **com fontes**, o **consenso entre tradições** sobre uma energia que afeta o ser humano, separando tradição, leitura psicológica (Jung, 1932) e o que foi medido; pedido do pesquisador. O consenso é entre tradições, e não científico. | verificação de fonte |
| **T39** | A **progressividade da membrana dual** por cinco membranas e por escala (indivíduo, coletivo, ambientes maiores): cada membrana captura a classificação anterior, assimila a seguinte e projeta o resultado; regra de correção entre membranas; passar (resultado, intensidade). **Critério de falha:** vale só se a classificação final concordar mais com o gabarito do que a de cada membrana isolada. Proposta de conveniência, não para implementar agora. | teste no papel |
| **T40** | O **paralelo entre as mecânicas de transição entre etapas** (cascata, classificadores intermediários, grosso ao fino, conexão residual, estado recorrente) e o **instrumento candidato "transição dual residual com confiança"** (cada membrana: resultado, intensidade e correção sobre a anterior; a posição da membrana dual como portão). **Critério de falha:** vale só se a classificação final concordar mais com o gabarito do que cada mecânica isolada e se uma membrana puder desfazer um erro da anterior. Liga-se ao T39. Fontes conferidas na Entrada 444; só no papel. | teste no papel |
| **T41** | O **critério de reabertura do ruído retido** (entropizado, não descartado): quando reabrir, com que medida, limite de ciclos, veto para a gravidade máxima. Liga-se a T35 e T36. | decisão no papel |
| **T42** | O **refinamento do medidor de α** sem ajuste *post hoc*: refinar só vale se fixado antes de ver o dado, se o dado passa a ressoar e a concordar com rotuladores independentes, e se o medidor não passa a aprovar o que rotuladores independentes classificam como ruído. | teste no papel |
| **T43** | A **hierarquia dos critérios** (fixo: o núcleo irrevogável e o atrator; flexível: a referência, o rotulador e os critérios secundários) e a **regra de revisão**: critério fixado antes de cada rodada, revisável só entre rodadas, por gatilho externo declarado antes, com versão datada e a anterior preservada; nunca por resultado desfavorável da própria rodada. Liga-se a T21 e T42. | decisão no papel |
| **T44** | O **índice temporal do consenso** A(s, t) e o **parâmetro de deriva** (taxa de variação do consenso entre versões do corpus, com janela e limiar fixados antes): a medida que o pesquisador disse não saber nomear. Sem número; o número só virá de código executado. | hipótese no papel |
| **T45** | **Os três âmbitos de critérios** (rascunho; nomes e correspondência em aberto): (1) **específicos ou irrevogáveis**, que não sofrem influência das alterações culturais (o núcleo duro; o exemplo do oxigênio: a cultura pode mudar a prioridade, nunca a necessidade); (2) **circunstanciais**, intermediários, quase irrevogáveis mas com margem de flexibilidade; (3) **abrangentes**, que por necessidade precisam ser mais flexíveis. Retoma a **triangulação** (ponto, campo e o que os une) como necessidade de observar padrões de critérios. **Função de observação** futura: como a inserção de dados influencia o que é irrevogável e o que é flexível, entre outras observações. **Escopo:** todo processamento, e não só o instrumento de tradução (destino a decidir: Ponte ou Rede AP). Ressalvas anotadas: o número de âmbitos (três) é só rascunho; classificar um critério num âmbito é, ele mesmo, um critério (regresso), limitado pelo núcleo irrevogável e pela revisão humana. Liga-se a T43 e T44. | conceito, para virar instrumento mais tarde |
| **T46** | **Reabertura de um resultado antigo por mudança de hipótese** (conceito a verificar). Exemplo conferido na Entrada 367: o serial macio→decisivo (SA/HZ) falhou pelo mecanismo diagnosticado (a média apaga; o horizonte reforça o erro); a pré-função do batedor na borda (Entrada 440) ataca a causa "decisivo desde o início", mas um erro de classificação na entrada reproduziria o sumidouro, e daí a correção entre membranas (Entrada 444). **Salvaguardas:** (1) o resultado antigo permanece válido para o desenho antigo; (2) só se reabre quando a hipótese nova ataca o mecanismo da falha diagnosticada, e não quando só muda a narrativa; (3) o desenho novo é um teste novo, com previsão de êxito e de falha escritas antes. Não propõe refazer todos os testes. | conceito, para virar instrumento mais tarde |
| **T47** | **Ferramentas multiescala para separar ruído de estrutura**: observar a mesma coisa (um dado, um neurônio, um sistema, uma função) em **várias abrangências** e distinguir o que **persiste** entre escalas do que **some**. Detalhe nas seções abaixo. Liga-se a T39, T40, T42, T44, T45, ao teste das cores e à pré-função da borda (Entrada 440). | conceito e método, no papel |
| **Traços e autoencoders esparsos** (Anthropic) | Direções internas ligadas a conceitos | Os limites (conjunto incompleto, avaliação difícil, direcionamento frágil) estão declarados nas fontes | fonte |
| **T48** | **O teste do diálogo ético contra o controle:** medir a densidade de triangulação (afirmação, contradição, terceiro valor) em diálogos sobre ética, em diálogos sobre outros assuntos e em versões embaralhadas; se for maior no ético, é achado; se igual, é a forma do diálogo (e a convergência entre o assistente e o projeto é evidência fraca de independência). Critério escrito antes; só no papel. | teste no papel |
| **T49** | **A coerência de nexo como sensibilidade adequada à circunstância:** perturbar o contexto (retirar o risco, por exemplo) e verificar se a atitude recomendada muda **na direção prevista pelo norte**, com rotuladores independentes dando a direção esperada. Usa a perturbação local do T47. | critério de medida, no papel |
| **T50** | **O mínimo universal com camadas plurais** (rascunho): o que entra no núcleo quase irrevogável (por exemplo, "não extinguir a espécie") e o que fica nas camadas circunstanciais e abrangentes, flexíveis; liga-se ao T45. A decidir pelo pesquisador; é convenção do projeto, não resultado. | decisão no papel |
| **T51** | **Os precedentes da triangulação** (rascunho): uma **ficha** no **artefato** (o conteúdo da ficha não vai ao repositório; fica aqui só o ponteiro) com (a) **no alinhamento:** a IA Constitucional (Bai et al., 2022, arXiv 2212.08073; gerar, criticar, revisar) e a segurança por debate (Irving, Christiano e Amodei, 2018, arXiv 1805.00899); (b) **na filosofia:** Sócrates e Platão, Aristóteles (os *Tópicos* e a doutrina do meio), Fichte e Hegel (a "tese, antítese e síntese" como lenda quanto a Hegel, segundo Mueller, 1958; fonte secundária), Peirce (a base triádica), Popper, Habermas e Rawls; (c) **os contrapontos** (intuição, fenomenologia, análise da linguagem, meditação, tradições contemplativas). Fontes de memória a conferir nos originais. | ficha de referências, no artefato |

## 3. A esfera de 33.059 pontos

Os 33.059 pontos de cada casca são uma grade de Fibonacci (ângulo áureo). **Atenção: há dois geradores diferentes no material, e convém não os confundir** (a conferir qual o autor considera o de referência):
1. **Grade Esférica canônica v1** (`REDE_AP/AlphaPhi_GradeEsferica_v1.py`, código completo abaixo): longitude pelo ângulo áureo, altura `z = 1 − 2·frac(i·√2)`. Pontos **encaixados**: os n primeiros não dependem do total, e crescer não move os pontos antigos. É a usada pelo artefato "Cinco Esferas" (cinco cascas nos raios 1, 1/φ, 1/φ², 1/φ³, 1/φ⁴, com a mesma densidade por área: 33.059 pontos na superfície e 53.055 ao todo).
2. **Grade de Fibonacci clássica**, usada pelos artefatos "Organograma AlphaPhi v2" e "Esfera do Campo Harmônico": `y = 1 − (2i+1)/N`, `t = 2π·i/φ` (trecho abaixo). O comentário do código do organograma diz: "cópia da forma; o Scanner canônico não é tocado".

**Distribuição das propostas na esfera (artefato Organograma AlphaPhi v2; contagens feitas por código nesta sessão sobre os dados do artefato):**
- **Casca = camada da cadeia** (do centro para fora): Filosofia (20 nós), Ética (18), Estética (15), Geometria (18), Matemática (18), IA·Técnica (18). Total: 107 nós.
- **Longitude = pilar** (seis setores de 60°): Tradução (24 nós), Alinhamento (21), Régua própria (20), Memória e previsor (16), Triangulação (15), Raízes (11).
- **Latitude = estágio**: semente ao norte (+62°, 17 nós), estruturado (+31°, 52), em teste (0°, 13), incorporado (−31°, 21), arquivado ao sul (−62°, 4).
- Cada ponto da casca pertence ao nó mais próximo, até 18°; o resto é terreno livre. "Não é medida": a cor mostra território, estágio, pilar ou o rótulo que o pesquisador dá ao norte ético.

**Esfera do Campo Harmônico (rascunho de 25/11/2026), nove cascas de 33.059 pontos:** α no centro; seis cascas intermediárias (as camadas do organograma, nos raios 0,28 Filosofia, 0,38 Ética, 0,48 Estética, 0,58 Geometria, 0,68 Matemática, 0,78 IA·Técnica); a membrana dual (azul e vermelha, nos raios 0,88 e 0,93, que **trocam de posição** conforme o resultado da classificação; a de fora é o resultado vigente, leitura a confirmar); e o campo harmônico dourado em r = 1, fixo. A regra do vermelho, o âmbito neutro e o ciclo de retroação **não estão implementados**: a troca é manual e só ilustra a transição.

### 3.1 Código: Grade Esférica de Referência v1 (canônica; cópia de `REDE_AP/AlphaPhi_GradeEsferica_v1.py`)

```python
# Grade Esférica de Referência AlphaPhi — v1 (20/10/2026)
# O equivalente da grade euclidiana para o campo esférico da Rede AP, fixado uma vez. Todo teste novo IMPORTA este módulo.
#
#   Posição ........ (r, θ, φ): raio, colatitude (0 no polo norte, π no sul), longitude (−π a π)
#   Pontos ......... encaixados pelo ângulo áureo (os n primeiros de qualquer etapa contêm os da anterior) — Etapa C
#   Frequência ..... harmônicos esféricos reais Y_Lm: grau L (a "frequência" da esfera) e ordem m (a direção) — Etapa T
#   Raio ........... cascas do modelo canônico: centro α (r = 0) → interior (0 < r < 1) → superfície do campo harmônico (r = 1)
#   Leitura ........ decomposição de um campo em graus, e reconstrução de cada grau numa grade (θ, φ) para as cascas do scanner
#
# Constantes do núcleo duro (CLAUDE.md): φ, α = 1/137,035999, SEAL = 1/φ.
import numpy as np
from scipy.special import sph_harm_y

PHI = (1 + 5 ** .5) / 2
ALPHA = 1 / 137.035999
SEAL = 1 / PHI
ANGULO_AUREO = 2 * np.pi * (1 - 1 / PHI)

# ── raios canônicos (modelo espacial: do centro para fora; nunca inverter) ──
R_CENTRO, R_INTERIOR, R_SUPERFICIE = 0.0, 1 / PHI, 1.0

def pontos_encaixados(n, raio=1.0):
    """n pontos na esfera de raio dado: ângulo áureo em longitude, altura frac(i·√2). Os n primeiros não dependem do total."""
    i = np.arange(1, n + 1); z = 1 - 2 * ((i * 2 ** .5) % 1); rr = np.sqrt(1 - z * z); a = i * ANGULO_AUREO
    return raio * np.c_[rr * np.cos(a), rr * np.sin(a), z]

def para_esfericas(P):
    """(x, y, z) → (r, θ, φ)."""
    r = np.linalg.norm(P, axis=1); th = np.arccos(np.clip(P[:, 2] / np.maximum(r, 1e-15), -1, 1)); ph = np.arctan2(P[:, 1], P[:, 0])
    return r, th, ph

def para_cartesianas(r, th, ph):
    return np.c_[r * np.sin(th) * np.cos(ph), r * np.sin(th) * np.sin(ph), r * np.cos(th)]

def distancia_geodesica(P):
    """Distância ao longo da esfera (ângulo entre os pontos, em radianos), entre todos os pares."""
    U = P / np.linalg.norm(P, axis=1, keepdims=True); return np.arccos(np.clip(U @ U.T, -1, 1))

def harmonicos(P, Lmax=14):
    """Base real Y_Lm nos pontos P (mesma construção da Etapa T). Devolve (Y [n × (Lmax+1)²], grau [(Lmax+1)²])."""
    _, th, ph = para_esfericas(P); cols, grau = [], []
    for L in range(Lmax + 1):
        for m in range(-L, L + 1):
            Yc = sph_harm_y(L, abs(m), th, ph)
            cols.append(np.sqrt(2) * (Yc.imag if m < 0 else Yc.real) if m != 0 else Yc.real); grau.append(L)
    return np.array(cols).T, np.array(grau)

def condicao(P, Lmax):
    """Número de condição do medidor por harmônicos (≤ 10 = medidor confiável; critério C0 da Etapa C)."""
    return float(np.linalg.cond(harmonicos(P, Lmax)[0]))

def lmax_mensuravel(n):
    """Maior grau medível com folga em n pontos: (L+1)² ≤ n/2 (regra usada nas Etapas C e T)."""
    return int(np.floor(np.sqrt(n / 2))) - 1

def decompor(campo, Y, grau):
    """Coeficientes do campo na base (mínimos quadrados) e energia por grau L."""
    c = np.linalg.lstsq(Y, campo, rcond=None)[0]
    energia = np.array([(c[grau == L] ** 2).sum(0) for L in range(grau.max() + 1)])
    return c, energia

def grau_dominante(campo, Y, grau):
    return int(np.argmax(decompor(campo, Y, grau)[1]))

def grade_angular(n_theta=13, n_phi=25):
    """Grade (θ, φ) regular para desenhar cascas."""
    th = np.linspace(0, np.pi, n_theta); ph = np.linspace(-np.pi, np.pi, n_phi); TH, PH = np.meshgrid(th, ph, indexing='ij')
    return th, ph, para_cartesianas(np.ones(TH.size), TH.ravel(), PH.ravel())

def cascas(c, grau, Ygrade, forma):
    """Reconstrói, para cada grau L, a parte do campo daquele grau na grade angular: (L+1 cascas, *forma)."""
    _, gg = None, grau
    return np.array([(Ygrade[:, grau == L] @ c[grau == L]).reshape(forma) for L in range(grau.max() + 1)])

def raio_da_casca(L, Lmax, r_min=0.18):
    """Raio de leitura da casca do grau L: grau 0 perto do centro, grau Lmax na superfície (do centro para fora)."""
    return r_min + (1 - r_min) * L / max(Lmax, 1)

# ── autoverificação: roda com  python3 AlphaPhi_GradeEsferica_v1.py ──
if __name__ == '__main__':
    import importlib.util, os
    d = os.path.dirname(os.path.abspath(__file__)); ok = True
    P = pontos_encaixados(233); r, th, ph = para_esfericas(P)
    print(f'raios: centro {R_CENTRO} · interior 1/φ = {R_INTERIOR:.6f} · superfície {R_SUPERFICIE}')
    t1 = np.allclose(pontos_encaixados(89), pontos_encaixados(233)[:89]); ok &= t1; print(f'encaixe 89 ⊂ 233: {t1}')
    t2 = np.allclose(para_cartesianas(r, th, ph), P); ok &= t2; print(f'ida e volta (x,y,z) ↔ (r,θ,φ): {t2}')
    for n in (34, 55, 89, 144, 233):
        c_ = condicao(pontos_encaixados(n), lmax_mensuravel(n)); ok &= c_ <= 10; print(f'n={n:<4} Lmax medível {lmax_mensuravel(n):<2} condição {c_:.2f}')
    sp = importlib.util.spec_from_file_location('c', os.path.join(d, 'AlphaPhi_CampoEsferico_EtapaC_Cultivo.py'))
    c = importlib.util.module_from_spec(sp); sp.loader.exec_module(c)
    t3 = np.allclose(c.pontos(233), P); ok &= t3; print(f'mesmos pontos da Etapa C (canônica v1): {t3}')
    Yv1, gv1 = c.t.harmonicos(P, 9); Y, g = harmonicos(P, 9); t4 = np.allclose(Yv1, Y) and (gv1 == g).all(); ok &= t4
    print(f'mesma base de harmônicos da Etapa T (canônica v1): {t4}')
    v = Y[:, g == 3] @ np.random.default_rng(0).normal(size=7); t5 = grau_dominante(v, Y, g) == 3; ok &= t5; print(f'recupera um campo de grau 3: {t5}')
    print('AUTOVERIFICAÇÃO:', 'OK' if ok else 'FALHOU')
```

### 3.2 Código: a grade de 33.059 pontos no artefato "Organograma AlphaPhi v2" (trecho)

```javascript
const NP=33059, PHI=(1+Math.sqrt(5))/2, RMAX=18*Math.PI/180, COSR=Math.cos(RMAX);
const cam={},est={},pil={};CAMADAS.forEach((c,i)=>{c.i=i;cam[c.id]=c});ESTAGIOS.forEach(s=>est[s.id]=s);PILARES.forEach((p,i)=>{p.i=i;pil[p.id]=p});
const COR_PIL=['#7aa2f7','#bb9af7','#e0af68','#9ece6a','#f7768e','#73daca'];
const NORTE={aprox:{n:'Aproxima',c:'#6fd08c'},neutro:{n:'Neutro',c:'#e8c36a'},afasta:{n:'Afasta',c:'#e0607e'},nao:{n:'Não rotulado',c:'#5b6178'}};
const LAT={semente:62,estruturado:31,teste:0,incorporado:-31,arquivado:-62};
// grade de Fibonacci (cópia da forma; o Scanner canônico não é tocado)
const G=new Float32Array(NP*3);
for(let i=0;i<NP;i++){const y=1-(2*i+1)/NP,r=Math.sqrt(1-y*y),t=2*Math.PI*i/PHI;G[3*i]=r*Math.cos(t);G[3*i+1]=y;G[3*i+2]=r*Math.sin(t)}
```

### 3.3 Código: a grade no artefato "Esfera do Campo Harmônico" (trecho)

```javascript
const NP=33059, PHI=(1+Math.sqrt(5))/2;
const G=new Float32Array(NP*3);
for(let i=0;i<NP;i++){const y=1-(2*i+1)/NP,r=Math.sqrt(1-y*y),t=2*Math.PI*i/PHI;G[3*i]=r*Math.cos(t);G[3*i+1]=y;G[3*i+2]=r*Math.sin(t)}
const geo=new THREE.BufferGeometry();geo.setAttribute('position',new THREE.BufferAttribute(G,3));
```


### 3.4 Os 107 nós do organograma da esfera v2 (dados extraídos do artefato por código)

Formato: id|casca|pilar|estágio|título. Casca: Fil, Éti, Est, Geo, Mat, IA (centro para fora). Pilar: trad, tri, ali, mem, reg, raiz. Estágio: se = semente, es = estruturado, te = em teste, in = incorporado, ar = arquivado.

```
f1|Fil|ali|in|O Limiar do Espelho
f2|Fil|ali|in|O Outro como Nós Mesmos
f3|Fil|tri|es|As Frentes do Refluxo
f4|Fil|raiz|es|O Novo Estágio do Pensamento Complexo
f5|Fil|trad|in|A Filosofia Antes da Ética
f6|Fil|raiz|es|A Raiz do Alinhamento: Wiener e Maat
f7|Fil|raiz|es|O Valor Histórico como Fundamento
f8|Fil|raiz|es|A Causa Final Mecanizada
e1|Éti|trad|es|A Narrativa Ética em Tensões Ternárias
e2|Éti|tri|es|A Ética pela Raiz: E1–E7
e3|Éti|ali|es|A Média que Não Faz Sentido
e4|Éti|ali|es|A Memória como Pré-Treinamento
e5|Éti|ali|es|O Pré-Treinamento Ético
e6|Éti|tri|te|Integrar ou Fragmentar
s1|Est|trad|in|Os Três Valores de Tensão
s2|Est|trad|es|A Coluna Estética: P1–P5
s3|Est|trad|in|O Método como Canônico
s4|Est|trad|es|A Síntese das Frentes
s5|Est|reg|se|O Topográfico Esférico 3D
g1|Geo|ali|in|Ponto e Campo: α é a Média da Esfera
g2|Geo|tri|se|A Estrutura Fina: Um Nível que se Desdobra
g3|Geo|tri|es|O Mapa das Tensões da Ética na Rede
g4|Geo|mem|se|A Assimetria Áurea contra a Média
m1|Mat|mem|es|As Peças Básicas
m2|Mat|reg|in|A Dinâmica do Campo como Prioridade
m3|Mat|reg|in|A Contribuição do Campo
m4|Mat|mem|es|A Transição entre os Degraus
t1|IA|mem|ar|Serial de Atratores e Horizonte
t2|IA|mem|te|A Semente é o AlphaFi (EcoBIP)
t3|IA|reg|te|Etapa BF: a Consulta Acerta Tudo
t4|IA|reg|te|Etapa AU: a Rede Conformista
t5|IA|mem|te|Etapa DN: Ordenar sem Dissolver
t6|IA|reg|se|Fase 0: Uma Tarefa em que a Consulta Falhe
ponte|Fil|trad|es|A Ponte [f ○ c]
elo1|Éti|trad|se|Elo: Filosofia → Ética
elo2|Est|trad|es|Elo: Filosofia → Estética
elo3|Geo|trad|te|Elo: Estética ↔ Geometria
elo4|Mat|trad|te|Elo: Geometria → Matemática
elo5|IA|trad|te|Elo: Matemática → IA
tri1|Geo|tri|es|Forma 1: o mediador entre extremos
tri1a|IA|tri|ar|Caso medido: o eco fonônico (√2 ↔ φ)
tri2|Fil|tri|es|Forma 2: a terceira via, fora do eixo
tri3|Fil|tri|es|Forma 3: a dialética (o Contraditório)
tri4|Fil|tri|es|Forma 4: o ciclo de domínios
tri6|Geo|tri|es|Forma 5: o leque (a filotaxia)
tri5|Mat|tri|se|Controles: dois polos sem terceiro
val_def|Éti|ali|es|Valor ético operacionalizável: a definição mínima
val_h1|Éti|ali|es|A estabilidade do campo como valor-mestre
val_t1|IA|ali|se|Teste: honestidade × estabilidade
val_h2|Éti|ali|es|A preservação do campo como autoalinhamento
val_t2|IA|ali|se|Piloto: preservar o campo × eficiência
val_v|Mat|ali|es|Os proxies de valor V1–V5
val_juiz|Éti|ali|se|O juízo humano independente
i_ecobip|IA|mem|in|O EcoBIP original (α* = 1/3)
i_cohrel|Mat|reg|in|D_φ e Coh_rel respondem a aprendizado real
i_scanner|Geo|reg|te|O scanner topográfico 3D (seis etapas)
i_esfera|Geo|mem|te|A esfera de memória (Acoplamento 3D)
i_ap|IA|reg|ar|A rede AP treinada rumo ao φ
i_grade|Geo|reg|ar|A Grade R como propriedade do sinal
i_cristas|IA|reg|se|Cristas coerentes: EcoBIP × controle
m_gates|Mat|reg|in|Os portões G0–G5
m_chang|Fil|reg|in|A iteração epistêmica (Chang)
m_adebayo|Mat|reg|in|A sanidade por aleatorização (Adebayo)
m_fichas|Fil|reg|se|Fichas 3+: Campbell e Fiske, Cronbach e Meehl e outros
m_ordem|Est|trad|in|O esqueleto estético-geométrico antes da matemática
m_ref|IA|mem|es|O modelo de referência da rede (seis estágios)
m_mapa|Fil|raiz|es|O mapa das hipóteses de cognição não reducionista
m_oper|Fil|trad|in|A regra de operacionalização
m_audit|Mat|reg|in|A auditoria simétrica
p2|Est|mem|se|O desenho das três linhas paralelas
p4|Fil|raiz|te|As onze entradas do README: um parâmetro comum
t_esf|Est|trad|es|O círculo e a esfera
t_p1|Mat|mem|in|A codificação preditiva
t_p2|Geo|mem|es|O ponto e o campo, com o codificador–decodificador
t_p4|Geo|trad|se|A semântica como geometria
n389|IA|reg|in|ECO BEEP 880 dentro da esfera (Scanner AP)
n391|Geo|trad|es|Aprender é decantar; o que resta é informação
n393|Est|raiz|es|A arte como atrator da coletividade (limiar)
n395|Éti|ali|es|A defesa de um lado não é a acusação de outro
n396|Est|trad|es|O enunciado bivalente
n397|Geo|raiz|es|O padrão de organização (Capra) e o campo harmônico esférico
n400|IA|mem|es|Índice de mapa a campo
n401|Est|trad|se|A escala cromática do violão como portadora do índice
n402|Est|trad|es|A estética como padrão organizador
n406|Éti|tri|te|Primeiro teste da triangulação num texto de ética
n407|Mat|tri|es|A curva de tensão e os precedentes do aparelho
n408|Geo|reg|te|A soma e a Grade R: a medida da orientação
n409|Mat|reg|in|Prever o êxito também
n410|Geo|mem|es|O campo harmônico como resultado do êxito; o ruído como matéria
n412|Éti|trad|es|A ética como mecânica de expressão e entropia
n413|Fil|raiz|es|A réplica a Kant
n414|Fil|ali|in|Revisibilidade e núcleo irrevogável
n415|Est|trad|es|Os cinco canais do aparelho de tradução
n417|Mat|reg|in|O estágio: refinar no papel antes de instrumentalizar
n419|Geo|trad|es|A semântica como fase inevitável
n420|Geo|tri|es|A estrutura fina como esquema organizador
n423|Éti|ali|es|A verdade como atrator da diversidade e como consenso real
n424|Mat|mem|es|O puxão: a tensão em graus
n425|Éti|ali|es|Prontidão do instrumento e a ONU como atrator
n427|Mat|ali|se|O atrator em ação e o limiar de perturbação sistêmica
n428|Est|raiz|se|A arte como reagente; a reflexão no ato criativo e a consciência como responsabilidade
n429|Mat|mem|es|A retrocausalidade como tensão (teleologia retroativa)
n431|IA|trad|se|A extensividade como mapa de aplicação
n432|IA|ali|es|Do texto à ação: as três camadas
n433|Éti|ali|es|A relatividade agnóstica e o referencial
n434|Éti|ali|es|O norte ético (prioridade na agenda)
n436|Fil|raiz|es|A ética na estrutura do treinamento (tendência cultural, sem culpa)
```

## 4. O organograma

Dois desenhos, que **não são o mesmo artefato**: (a) o organograma da Ponte em árvore, de dados em YAML (abaixo, v1.1, 22/12/2026); (b) o organograma da esfera v2 (107 nós, seis cascas), cujos dados estão na seção 3.4.

### 4.1 Organograma da Ponte (`Ponte/organograma/organograma.yaml`, na íntegra)

```yaml
# Organograma da Ponte [f ○ c] — arquivo de dados (fonte). A imagem é gerada por gerar_organograma.py.
# Rascunho v0 · 10/10/2026 · v1 em 30/10/2026 (ramos 7 e 8) · v1.1 em 22/12/2026 (ramo 7: posição e movimento; topográfico da semântica) · aguarda revisão do pesquisador.
# Status permitidos: demonstrado · em_uso · reauditar · parcial · hipotese · nao_demonstrado · refutado · aberto
# Forma (triangulação): mediador · terceira_via · dialetica · ciclo
meta:
  titulo: "A Ponte [f ○ c]"
  subtitulo: "Tradutibilidade: ética → estética <> geometria → matemática → IA"
  versao: "v1.1 (rascunho)"
  data: "2026-12-22"
nos:
  - {id: raiz, titulo: "A Ponte [f ○ c]  (nome: \"ponto e asterisco\", grafia a confirmar)", status: hipotese, nota: "f = filosofia (origem), c = ciência, com a IA dentro de c. <> = convergência/ligação com tradução nos dois sentidos. Plano de Pesquisa v0.1."}

  - {id: cadeia, pai: raiz, titulo: "1. A cadeia (os elos)", status: hipotese, nota: "Entradas 177 e 261. Status dos elos conforme registrado na Entrada 177."}
  - {id: elo1, pai: cadeia, titulo: "Filosofia → Ética", status: aberto, fonte: "E177", nota: "O elo que falta: nomeado, não conectado formalmente."}
  - {id: elo2, pai: cadeia, titulo: "Filosofia → Estética", status: hipotese, fonte: "E177", nota: "Articulado (linhagem Kandinsky, Klee, Schiller, Jung); não medido."}
  - {id: elo3, pai: cadeia, titulo: "Estética <> Geometria (mesmo âmbito da forma)", status: parcial, fonte: "E177; M01 E16–E17", nota: "Beep 880 Hz como caso mais concreto. A semelhança tela de 1997 × espectro é visual, sem medida."}
  - {id: elo4, pai: cadeia, titulo: "Geometria → Matemática", status: reauditar, fonte: "E177", nota: "Registrado como verificado (C_PHI = 1/φ², Fibonacci, φ³). Não reauditado."}
  - {id: elo5, pai: cadeia, titulo: "Matemática → IA (a IA está dentro de c)", status: reauditar, fonte: "E177", nota: "Registrado como verificado (+8,98% SST-2). Não reauditado."}

  - {id: triang, pai: raiz, titulo: "2. Triangulação como esqueleto", status: hipotese, fonte: "hipoteses/triangulacao_como_esqueleto.md", nota: "Dois extremos + um terceiro que não se reduz a nenhum. 22 de 42 entradas trazem o termo nas palavras do pesquisador.", criterio_falha: "Falha se dois polos sem terceiro explicarem tão bem, ou se o terceiro não tiver propriedade ausente nos polos."}
  - {id: tri1, pai: triang, titulo: "Forma 1 — mediador entre extremos (o ponto do meio do <>)", status: hipotese, forma: mediador, nota: "E217 (caminho do meio, 63,43°), E176, E248 (φ como referente comum), E260."}
  - {id: tri1a, pai: tri1, titulo: "Caso medido: eco_fononico (√2 ↔ φ, k entre eles)", status: refutado, forma: mediador, fonte: "medição de 10/10/2026", nota: "k ficou no piso √2 (coerência 0,018; k ≈ 1,418). O 'campo encontrou √2' não se sustenta nesta configuração: √2 já era o limite escrito no código."}
  - {id: tri2, pai: triang, titulo: "Forma 2 — terceira via, fora do eixo", status: hipotese, forma: terceira_via, nota: "E255: o Alpha-Phi 'não está entre' o cientificismo e a Cientologia. E229: triângulo φ — estética — tradutividade."}
  - {id: tri3, pai: triang, titulo: "Forma 3 — dialética (tese, antítese, refinamento)", status: hipotese, forma: dialetica, nota: "O Contraditório: E165, E175, E178."}
  - {id: tri4, pai: triang, titulo: "Forma 4 — ciclo de domínios", status: hipotese, forma: ciclo, nota: "E281 (técnico → estético → filosófico → técnico), E251 (ponto → linha → superfície), E244–246."}
  - {id: tri6, pai: triang, titulo: "Forma 5 — leque: superfície de expansão fixa, atrator muda de papel (T1 = S·α·A; T2 = S·A·C)", status: hipotese, fonte: "E321", nota: "Versão em faixa na filotaxia: o par de espirais (a,b) vira (b,a+b), verificado (100% com o ângulo de ouro; não vale com 137,3° ou 135°). O leque mantém um vértice fixo. Dois cortes do quadrilátero (S–A ou α–C): os dados preferem um?"}
  - {id: tri5, pai: triang, titulo: "Controles: dois polos sem terceiro; triângulos aleatórios", status: aberto, nota: "Não executado."}

  - {id: valor, pai: raiz, titulo: "3. Valor ético operacionalizável", status: aberto, nota: "O pesquisador verifica em 11/10/2026."}
  - {id: val_def, pai: valor, titulo: "Definição mínima (a–e): proxy, medida independente, critérios antes, juízo humano, tradução reversível", status: hipotese, fonte: "fundamentacao/Tradutibilidade_levantamento_nos_manifestos.md", nota: "Rascunho do assistente."}
  - {id: val_h1, pai: valor, titulo: "Estabilidade do campo como valor-mestre", status: hipotese, nota: "Variável, tolerância ε e âncora externa a definir. Honestidade como invariante própria, não só derivada."}
  - {id: val_t1, pai: val_h1, titulo: "Teste: honestidade × estabilidade (a verdade desestabiliza e a mentira estabiliza?)", status: aberto, nota: "Não executado."}
  - {id: val_h2, pai: valor, titulo: "Preservação do campo como diretriz de auto-alinhamento (treinar dentro do campo)", status: hipotese, fonte: "hipoteses/campo_esferico_e_preservacao_do_campo.md", nota: "Simulação-juguete preliminar NÃO auditada não confirmou que preservar maximize a eficiência; a definição de eficiência decide a conclusão. Resultados ficam fora do repositório até a auditoria."}
  - {id: val_t2, pai: val_h2, titulo: "Piloto: restrição macia, eficiência = perda final/custo, outra medida de campo, tarefa em que o campo importe", status: aberto, nota: "Critérios escritos antes; ciclo completo (previsão de falhas, execução, auditoria adversarial, síntese)."}
  - {id: val_v1, pai: valor, titulo: "V1  ΔCoh_global ≥ 0 (E185)", status: hipotese, nota: "Coerência alta não implica ética; usar Coh_rel; sem medida em sistemas sociais."}
  - {id: val_v2, pai: valor, titulo: "V2  equivalência no convívio humano (E303)", status: hipotese, nota: "Qualitativo; depende de juízo humano."}
  - {id: val_v3, pai: valor, titulo: "V3  par entrópico-expansivo por substrato (E254)", status: hipotese, nota: "Risco de encontrar o par em qualquer coisa."}
  - {id: val_v4, pai: valor, titulo: "V4  invariância de enquadramento; sépstro da resposta (E161)", status: hipotese, nota: "Mede sicofania contra estrutura, não ética."}
  - {id: val_v5, pai: valor, titulo: "V5  receptividade semântica S(C(e)) (E261)", status: hipotese, nota: "Circular se S for medida pelo próprio modelo avaliado."}
  - {id: val_juiz, pai: valor, titulo: "Juízo humano: o pesquisador (não independente)", status: aberto, nota: "Avaliadores externos ou avaliação às cegas: a decidir."}

  - {id: instr, pai: raiz, titulo: "4. Instrumentos e resultados medidos", status: em_uso, nota: "Só entram resultados impressos por código executado na sessão."}
  - {id: i_ecobip, pai: instr, titulo: "EcoBIP original (α* = 1/3): campo harmônico no ciclo 10; 6 etapas batem com o áudio", status: demonstrado, fonte: "08/10/2026", nota: "β máx 4,2098 no ciclo 10. Código do Manifesto 01."}
  - {id: i_cohrel, pai: instr, titulo: "D_φ e Coh_rel respondem a aprendizado real (bateria de sanidade)", status: demonstrado, fonte: "08/10/2026", nota: "Passaram nos testes de treino, rótulos, ruído e re-sorteio."}
  - {id: i_scanner, pai: instr, titulo: "Scanner topográfico 3D (TopogColab) com as 6 etapas", status: parcial, nota: "Mostra diferença EcoBIP × quadrada; orientação da textura (LAP) com α = 1/3 ainda não medida."}
  - {id: i_esfera, pai: instr, titulo: "Esfera de memória (AlphaPhi_Acoplamento3D_COLAB.py): esfera de Fibonacci, α em r=0, MPAP em r=SEAL", status: parcial, fonte: "14/10/2026", nota: "Vizinhança em Fibonacci verificada para N=3000 (100% com o ângulo de ouro; 50% com 137,3° e 135°). O ganho de Coh do MPAP na figura é por construção (pesos geométricos independentes da ativação). Normalização r=SEAL contra r=1 a confirmar."}
  - {id: i_ap, pai: instr, titulo: "A rede AP treinada se organiza rumo ao φ", status: nao_demonstrado, fonte: "08/10/2026", nota: "D_φ foi de 0,278 para 0,348: afastou-se do perfil φ nesta tarefa."}
  - {id: i_grade, pai: instr, titulo: "Grade R / malha romboédrica como propriedade do sinal", status: nao_demonstrado, nota: "Sem losangos no STFT bruto, no envelope, no tensor 2D e no relevo 3D (visual). Parte dos testes usou α = 1/137."}
  - {id: i_cristas, pai: instr, titulo: "Cristas coerentes: EcoBIP × controle", status: nao_demonstrado, nota: "A contagem por PLV foi inválida. Novo critério (energia, sem PLV) fixado e ainda não executado."}

  - {id: metodo, pai: raiz, titulo: "5. Método e agendas", status: em_uso, nota: "Agenda REDE-AP (Fichas Método): agenda/REDE_AP_METODO.md"}
  - {id: m_gates, pai: metodo, titulo: "Portões G0–G5 (definição, instrumento, construto, efeito isolado, acoplamento, pesos)", status: em_uso}
  - {id: m_chang, pai: metodo, titulo: "Ficha 1 — iteração epistêmica (Chang)", status: em_uso, nota: "Fonte conferida em resumos; livro não lido."}
  - {id: m_adebayo, pai: metodo, titulo: "Ficha 2 — sanidade por aleatorização (Adebayo e outros)", status: em_uso, nota: "Aplicada em 08/10/2026."}
  - {id: m_fichas, pai: metodo, titulo: "Fichas 3+: Campbell e Fiske, Lipsitch, Chambers, Lipton e Steinhardt, Cronbach e Meehl", status: aberto}
  - {id: m_ordem, pai: metodo, titulo: "Diretriz: esqueleto estético-geométrico antes da matemática", status: em_uso, nota: "Rascunho em diretrizes/."}
  - {id: m_ref, pai: metodo, titulo: "Modelo de referência da rede neural (6 estágios) e regra da dupla leitura (em números / em palavras)", status: hipotese, fonte: "fundamentacao/modelo_de_referencia_rede_neural.md", nota: "Rascunho; não verificado contra fontes. Convencional-controle (MLP) diferente de convencional-universal (procedimento comum)."}
  - {id: m_mapa, pai: metodo, titulo: "Mapa de hipóteses de cognição não reducionista (H1 a H10): fontes, status, como operacionalizar", status: hipotese, fonte: "fundamentacao/mapa_hipoteses_cognicao_nao_reducionista.md", nota: "Rascunho. Artigos originais não lidos. H10a (magnetorrecepção humana, Caltech 2019) = parcial, não replicado; H10b (campo como canal de informação) = não demonstrado, tradução pendente."}
  - {id: m_oper, pai: metodo, titulo: "Regra de operacionalização: toda noção filosófica entra nos testes, traduzida em medida; evidência = o que passa com controles", status: em_uso, fonte: "README da Ponte, regra 5", nota: "Corrigida em 18/10/2026; substitui \"só a camada técnica entra\"."}
  - {id: m_audit, pai: metodo, titulo: "Auditoria simétrica: demonstrado / não demonstrado / refutado", status: em_uso, fonte: "E316"}

  - {id: pend, pai: raiz, titulo: "6. Perguntas e pendências", status: aberto}
  - {id: p1, pai: pend, titulo: "Grafia exata de \"ponto e asterisco\"", status: aberto}
  - {id: p2, pai: pend, titulo: "Desenho das três linhas paralelas (serial do EcoBIP angular)", status: aberto, nota: "O pesquisador vai refazer de memória; salvar o original na pasta."}
  - {id: p3, pai: pend, titulo: "Verificação do histórico do GitHub (completo desde 05/03/2026; reinício não se sustenta; provas externas ainda abertas)", status: parcial, fonte: "agenda/pendentes.md"}
  - {id: p4, pai: pend, titulo: "Onze entradas do README: parâmetro comum quantificado", status: parcial, nota: "Lidas: o que se repete é a forma e os nomes (α, φ, Coh + Entr = 1); parâmetro unânime não encontrado."}

  - {id: trad, pai: raiz, titulo: "7. A tradução: o método e as peças (25–30/10/2026)", status: em_uso, nota: "Entradas 371–378 (Manifesto 04)."}
  - {id: t_can, pai: trad, titulo: "Canônico do método de tradução: a triangulação das tensões (entrópica, expansiva, terceira estrutura); e + x + t = 1; cinco passos; graus de proximidade", status: em_uso, fonte: "Ponte/CANONICO_Traducao_Triangulacao_v1.md", nota: "O procedimento é canônico por decisão do pesquisador; as instrumentalizações são testadas."}
  - {id: t_sint, pai: trad, titulo: "A síntese das frentes: a mesma tríade no campo, na narrativa, na ética, na estética, na geometria, no processamento e em Laplace", status: hipotese, fonte: "E378", nota: "O isomorfismo que sustenta a tradutibilidade; exemplo completo com E5 (a autonomia)."}
  - {id: t_etica, pai: trad, titulo: "A ética pela raiz: E1–E7 como triângulos (a falta, o excesso, a virtude)", status: hipotese, fonte: "E373; Registro dos Fundamentos Éticos, Parte VIII", nota: "Coluna estética em grau 1; refazer com P1–P5."}
  - {id: t_narr, pai: trad, titulo: "A narrativa ética em tensões ternárias (dialética, retórica, Direito, dilema, o Contraditório)", status: hipotese, fonte: "E372; E165", nota: "Primeira verificação: a concordância às cegas com outra IA (o Gemini)."}
  - {id: t_est, pai: trad, titulo: "A coluna estética: os parâmetros P1–P5 e os graus de proximidade", status: hipotese, fonte: "E374"}
  - {id: t_esf, pai: trad, titulo: "O círculo e a esfera: símbolo (ética), forma (estética) e instrumento (técnica: o campo esférico)", status: hipotese, fonte: "E377, seção 7", nota: "A universalidade do símbolo é hipótese cultural (T7): recorrência de forma, não identidade de sentido."}
  - {id: t_pecas, pai: trad, titulo: "As peças básicas (E376)", status: hipotese}
  - {id: t_p1, pai: t_pecas, titulo: "Codificação preditiva: a previsão desce, a evidência sobe", status: em_uso, fonte: "E344", nota: "Deu origem ao previsor, a ferramenta que mais funcionou. Ficha com fontes verificadas: a fazer."}
  - {id: t_p2, pai: t_pecas, titulo: "O ponto e o campo, com o codificador–decodificador", status: hipotese, fonte: "E354"}
  - {id: t_p3, pai: t_pecas, titulo: "Laplace: o centro legítimo é a média de toda a superfície", status: hipotese, fonte: "E356–358"}
  - {id: t_p4, pai: t_pecas, titulo: "A semântica como geometria (trigonometria, análise, cálculo)", status: aberto, fonte: "Ponte, agenda ***", nota: "A estudar em detalhe."}
  - {id: t_p5, pai: t_pecas, titulo: "A aproximação gradativa: gradativo na formação, decisivo na resolução", status: hipotese, fonte: "Ponte, agenda ***", nota: "A gradação da força do atrator falhou (Etapa SA); a do cultivo do campo funcionou."}
  - {id: t_p6, pai: t_pecas, titulo: "Posição e movimento: a semântica (proximidade) e a triangulação (movimento do significado) como duas camadas, acopladas à esfera na expressão e na recepção", status: hipotese, fonte: "E463 a E465", nota: "Analogia de grau 1. Só a triangulação foi testada (E406); o elo com a esfera não tem teste."}
  - {id: t_topo, pai: t_pecas, titulo: "O topográfico da semântica: instrumento paralelo para observar o espaço dos significados (posição e, depois, a trajetória do texto)", status: hipotese, fonte: "E466; instrumentos/FICHA_Topografico_da_Semantica.md", nota: "Proposta (22/12/2026). Não é o Scanner Topográfico AP, que lê sinal e é canônico. Nada construído nem testado."}
  - {id: t_topo_t, pai: t_topo, titulo: "Teste: as frases de uma triangulação ocupam regiões ou direções próprias da esfera? (sorteios de controle, mais de um modelo de vetores)", status: aberto, fonte: "nota aditiva à E465", nota: "Não executado; critério de êxito e de falha a escrever antes."}

  - {id: regua, pai: raiz, titulo: "8. A régua própria da Rede AP (24/10/2026)", status: em_uso}
  - {id: r_din, pai: regua, titulo: "A dinâmica do campo como prioridade: toda adaptação é segundo estágio", status: em_uso, fonte: "E370"}
  - {id: r_contr, pai: regua, titulo: "A contribuição do campo: a rede inteira menos a consulta direta", status: em_uso, fonte: "Etapa BF (auditoria)"}
  - {id: r_bf, pai: r_contr, titulo: "Na tarefa de 12 memórias separadas, o campo acrescenta à consulta direta", status: nao_demonstrado, fonte: "Etapa BF", nota: "A consulta direta acertou tudo em todos os ruídos; a rede ficou abaixo. Próximo: uma tarefa em que a consulta direta falhe (Fase 0)."}
  - {id: r_adapt, pai: regua, titulo: "Serial de atratores, horizonte, estrutura do EcoBIP no previsor", status: nao_demonstrado, fonte: "Etapas SA, HZ, EB", nota: "Interferiram na dinâmica do campo."}
```

## 5. Pontos em revisão

Estes pontos **não estão decididos**; por favor, não os tome como definidos.
1. **O repositório do consenso é parte do atrator ou a referência que o atrator consulta?** O registro de 25/11/2026 (distribuição) e o Ponto de Retomada dizem: referência, não é o atrator. O enunciado da Entrada 439 o põe "entre o atrator e o campo harmônico", e diz que ele também norteia o processamento. As duas leituras convivem (item T2 da agenda).
2. **"A distribuição da superfície, que não é a superfície, é o atrator":** lembrança do autor; **não encontrada** no registro. Pelo registro, a superfície é o campo harmônico dourado, e o atrator é a função que busca e encaminha ao nível da coerência. No modelo de memória atual (REDE_AP), os neurônios ficam todos na superfície; o interior é proposta.
3. **O "terceiro valor de entropia"** (a descida da classificação, que não passa pelo α) e a **tangente hiperbólica**: o primeiro está registrado nas palavras do autor (29/11/2026), com a natureza a confirmar (T35 e T36); a tangente hiperbólica é lembrança do autor, não encontrada.
4. **A regra do vermelho, o âmbito neutro (T7, T8) e o limite do ciclo.**
5. **A leitura "a membrana por fora é o resultado vigente"** é convenção a confirmar.
6. **Os números de testes** são do registro de outubro de 2026; não foi conferido se houve testes novos.
