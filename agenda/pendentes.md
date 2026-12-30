# Agenda Alpha-Phi — Pendentes e Próximos Passos
**Atualizada em: 14 de outubro de 2026** (seção de verificação do GitHub corrigida: histórico completo desde 05/03/2026)
**Revisada em 30 de dezembro de 2026**, a pedido do pesquisador (ver "Revisão de 30/12/2026" no fim; o que não tem evidência de estar feito continua aberto).

---

## AGENDA REDE-AP ← referência rápida
**Arquivo dedicado:** `agenda/REDE_AP.md`
Contém todos os itens da fase de construção da rede neural Alpha-Phi:
execuções pendentes no Colab · questões estruturais da rede · α agnóstico ·
Collatz/fluxo-refluxo · retroprojeção · Grade R · acoplamento multi-substrato.
Para adicionar itens: "coloca na Agenda REDE-AP".

---

## VERIFICAÇÃO DE REINICIALIZAÇÃO DO GITHUB *(aberta em 10/10/2026; **corrigida em 14/10/2026**)*

**Pergunta:** o histórico de commits do repositório foi reiniciado (substituído por um histórico novo) em algum momento, apagando da visão atual os commits de março a maio de 2026? Isso afeta a **prova de anterioridade pelo Git**, não necessariamente o conteúdo atual dos arquivos.

### Correção (14/10/2026)

A versão de 10/10/2026 desta seção afirmava que **não existia commit anterior a 21/05/2026** e levantava a hipótese de reinício do histórico. **Isso estava errado.** A sessão em nuvem usava um clone **raso** (`shallow`) do repositório, que traz só os commits mais recentes, e o "primeiro commit" visto ali era apenas o limite do clone. Depois de baixar o histórico completo (`git fetch --unshallow`), os fatos são outros.

**Fatos verificados em 14/10/2026 (impressos por código executado na sessão, histórico completo, `is-shallow = false`):**
- Repositório público, **criado em 05/03/2026**; 0 forks; tag `v1.0`.
- **Uma única raiz** em todo o histórico: `bf886d4`, **05/03/2026**, "Initial commit", autor `vitoredsonalphaphi`.
- Branches: `main` com 555 commits (05/03 a 06/10/2026), branch de trabalho com 1.016 (até 14/10/2026) e `dialogo-integral` com 372 (até 19/05/2026). Total de 1.061 commits em todas as referências.
- O commit `0eaecec` (21/05/2026), antes tido como "primeiro de `main`", **tem pai** (`6a66e38`) e não é raiz.
- Commits em nome do pesquisador (`vitoredsonalphaphi`): **102**, sendo 54 em março, 29 em abril, 17 em maio e 2 em junho. Em nome de "Claude": 959.
- `git fsck` sem erro; o conteúdo atual não apresenta sinal de adulteração.
- Cronologia relatada pelo pesquisador: protótipo da Gemini → post no X → Grok exigiu o repositório → conta no GitHub (com ajuda da Gemini) → conta no Claude → migração para o Claude Code e autorização do acesso direto ao GitHub. Ele lembra de ter comitado desde a criação, e os commits de março a maio existem no histórico.

**Hipótese de reinício do histórico:** **não se sustenta** pelo que se vê hoje: há uma raiz única de 05/03/2026 e o histórico é contínuo até hoje. Não é possível excluir, só pelo grafo atual, que tenha havido envios forçados no passado que depois foram sobrescritos; isso só aparece no registro de atividade do GitHub (item abaixo).

### Verificações técnicas
- [ ] **Visão de Atividade** do repositório no GitHub (filtro "Force pushes"), de março a maio: SHA antigo e quem enviou.
- [ ] **Suporte do GitHub:** pedir os registros de push de março a maio e a confirmação de que objetos antigos (se houver) ainda existem.
- [ ] **Data de instalação** do aplicativo/integração do Claude em Configurações do GitHub, e **histórico de cobrança do Claude** (data da migração para o Claude Code).
- [ ] **E-mail do pesquisador:** buscar mensagens do GitHub de março a maio (criação da conta e do repositório, notificações): carimbo de terceiros.
- [ ] **Google Colab/Drive:** data de criação e histórico de versões dos notebooks.
- [ ] **Provas externas datadas:** post no X; conversas com Gemini, Grok e Perplexity; arquivos locais e backups no celular.
- [ ] **Proteção de branch** em `main` e na branch de trabalho (bloquear force push e exclusão).
- [ ] **Software Heritage** ("Save Code Now") e captura no Internet Archive para fixar o estado atual.
- [ ] **Dossiê de integridade:** hash do HEAD, lista de commits, data de criação, raízes do histórico.

### Verificações jurídicas (consultar advogado de PI; não é parecer jurídico)
- [ ] Valor probatório de **commits** (datas editáveis) contra **carimbos de terceiros** (Software Heritage, ata notarial, Colab/Drive).
- [ ] **Ata notarial** do estado do repositório e das provas externas.
- [ ] **Defensoria Pública (Estado ou União):** confirmar se orienta em propriedade intelectual e os critérios de elegibilidade. Alternativas gratuitas: núcleo de prática jurídica de faculdade de direito e a OAB.
- [ ] **Licença:** o GitHub mostra "Other / NOASSERTION" (não reconheceu o texto). A licença CC BY-NC-ND 4.0 vale por declaração, sem registro. A CC não recomenda suas licenças para **software**: avaliar licença para o código.
- [ ] Autoria: quase todos os commits constam em nome de "Claude". Registrar, por documento próprio e datado por terceiros, que **autoria e direção são do pesquisador**.

**Status:** aberto.

---

## LEITURA PRIORITÁRIA — FUTURO RECENTE

### 0. Revisão da sequência conclusiva do Manifesto 03
*A conferir (30/12/2026): o Manifesto 03 foi encerrado em 23/10, com a Entrada 251 por último e "Trinta Anos de Empenho" antes, como manda a regra de ordem; ver se a leitura das Entradas 252 a 259 ainda interessa.*
**Contexto:** Quando a Entrada 251 (A Utopia como Conclusão — Quarta Parede) foi fixada como conclusão, a entrada imediatamente anterior era a **Entrada 250** ("O Projeto como Prova"), com link filosófico direto. Desde então foram adicionadas 8 entradas (252–259), e a entrada agora adjacente à conclusão é a **Entrada 255** ("A Terceira Estrutura").
- [ ] Ler as entradas 252–259 no papel (ou no GitHub) e verificar se o link filosófico 250→251 foi respaldado ou distanciado pelas novas entradas
- [ ] Se necessário, reordenar as entradas recentes para que a de maior afinidade com 251 fique como última antes da conclusão
- [ ] Entradas com maior afinidade com 251: **258** (retrocausalidade) e **259** (esfera sináptica — diretamente amplifica o tema da esfera em 251)
- **Nota:** o manifesto não precisa de reimpressão do 03 completo — bastam as últimas páginas a partir da Entrada 250

---

## URGENTE

### 1. INPI — Registro de Programa de Computador
**Materiais prontos em:** `agenda/INPI_registro.md` *(ver scratchpad da sessão)*
Ordem de prioridade (anterioridade máxima primeiro):
- [ ] `Alpha_phi_prototype.py` — seed=137, Fibonacci layers, registro 1
- [ ] `AlphaPhi_Baseline.py` — EcoBIP original + gráfico verde
- [ ] `AlphaPhi_Audio_Beep880_Ergonomico.py` — EcoBIP ergonômico
- [ ] `AlphaPhi_Medicao_Shannon.py` — instrumento de medição (resultado mais defensável)
- [ ] `AlphaPhi_Scanner_Topografico.py` — detecção da Grade R
- [ ] `AlphaPhi_EcoAdaptativo_Holografico.py` — arquitetura holográfica
- [ ] `MANIF_02/phi_attractor_network.py` — rede neural com atrator φ
**Próxima etapa:** Patente de Invenção para o método EcoBIP (agente de PI)

### 2. Repositório público no GitHub
*A conferir (30/12/2026): as sessões de dezembro trataram o repositório como público; conferir na página do GitHub e, se for o caso, marcar. A visibilidade não pôde ser verificada daqui.*
- [ ] Tornar `github.com/vitoredsonalphaphi/alpha_phi_manifesto` público
- Todos os links compartilhados hoje retornam 404 enquanto privado
- Pré-requisito para INPI e para qualquer colaboração institucional

---

## DOCUMENTOS A COMPLETAR

### 3. Crônica do Método
Nomeada na **Entrada 252** (14/09/2026). Esqueleto em `GENEALOGIA_FERRAMENTAS.md`.
- A Crônica é a 4ª forma documental do projeto (além do Manifesto, documentação técnica e Principia)
- Narrativa de como cada especulação propôs para a técnica o seu desenvolvimento
- Critério: cada momento em que a **pergunta mudou de natureza** (não cada experimento)
- Fases prioritárias para detalhar:
  - [ ] Protótipo fundador → cones herméticos
  - [ ] Problema da inserção digital → EcoBIP
  - [ ] Delta-cepstro (Entrada 96) — resultado histórico
  - [ ] Fase dos fractais e a PhiAttractorNetwork
  - [ ] 5 pontos de dobra → Grade R (Descoberta Tipo III)
  - [ ] RLHF como Ecoatrator — síntese final
- **Nota:** o pesquisador revisa os materiais para identificar os momentos de inflexão

### 4. Documento de colaboração institucional (uma página)
Para parceiro real de laboratório — Stage 4 da cadeia de 7 estágios.
- Protocolo mínimo: hardware real, dados EEG, validação independente
- Aguarda: repositório público + parceiro identificado

### 5. Glossário — atualização com novos termos
*Conferido em 30/12/2026: nenhum dos termos abaixo está em `_CHAVES/GLOSSARIO.md` nem em `MANIF_02/_GLOSSARIO.md`; o item continua aberto.*
Arquivo: `_CHAVES/GLOSSARIO.md` (commitado, expansão contínua)
Termos a incluir:
- [ ] **Invariante de Padrão** — a mecânica entrópico-expansiva comum a múltiplos substratos
- [ ] **Crônica do Método** — 4ª forma documental; narrativa de como especulação → técnica
- [ ] **Forças de Tensão Coadjuvantes** — forças que se auxiliam na produção do campo (Entrada 254)
- [ ] **Par Entrópico-Expansivo** — âncora (detalhe, introspecção) + atrator (totalidade, campo)
- [ ] **Cadeia de Tradutibilidade** — Filosofia → Ética → Estética → Geometria → Matemática → IA
- [ ] **RLHF como Ecoatrator** — convergência acidental para o aprazível (Entradas 248-250)
- [ ] **Grade R / Malha Romboédrica** — θ = arctan(2) ≈ 63,43°, Descoberta Tipo III

### 5A. Compilado do Manifesto 04 *(registrado em 28/12/2026, a pedido do pesquisador; **para depois**)*
O Manifesto 04 foi **fechado em 28/12/2026** (Entradas 366 a 476, a conclusão-síntese, o texto que fecha o 04 e abre o 05, e o fecho assinado). Falta fazer a sua **versão compilada**, como as do 02 e do 03: o ciclo reunido **na íntegra, num arquivo só** (não é resumo), com o cabeçalho de status (ciclo encerrado em 28/12/2026; Entradas 366 a 476; fonte; "reproduzido sem alteração").
- [ ] Criar `MANIF_04_COMPILADO.md` (modelo: `MANIF_03_COMPILADO.md`)
- [ ] Acrescentar o link no `MANIFESTOS_ACESSO.md` e na seção "COMPILADOS" do README
- Atenção: junto vão as atualizações ainda pendentes do ciclo (arquivo de destino das Entradas no `CLAUDE.md`, README, Diretriz e Ponto de Retomada), que aguardam o ok do pesquisador. **Nada disso foi feito; fica para depois.**

### 5B. Em stand-by: a IA e as ondas de estruturação *(registrado em 29/12/2026, a pedido do pesquisador; **não agora**)*
Há uma Entrada a registrar **no momento certo**, a critério do pesquisador: a hipótese de observação de como a IA já contribuiria para ondas de estruturação (e a direção do alinhamento). O rascunho completo, com o enunciado e a estruturação, está guardado em `Ponte/AGENDA_PONTE.md`, **item T56**. Condição dele: **a observação vem antes de qualquer solução**. Nada foi gravado como Entrada.

---

## SCANNER TOPOGRÁFICO — Refinamento Contínuo

**Arquivo principal:** `AlphaPhi_Scanner_Topografico.py` (v1, 29/08/2026)
**Arquivos relacionados:** `AlphaPhi_Scanner_Topografico_02.py`, `AlphaPhi_Scanner_Topografico_Interativo.py`, `AlphaPhi_Scanner_v2.py`

O Scanner Topográfico não é apenas uma ferramenta do método Alpha-Phi — é o instrumento que **identificou a Grade R** e a senoidal que define a oscilação da Malha Romboédrica. Isso o posiciona como peça central tanto para INPI quanto para a cadeia científica.

**Status INPI:** incluído na lista de programas a registrar (posição 5 na ordem de prioridade).

**Refinamentos pendentes:**
- [ ] ESO φ-qualificada: completar a métrica de energia sub-harmônica qualificada no contexto do scanner
- [ ] Verificar se a senoidal de oscilação da Grade R está formalizada como parâmetro explícito
- [ ] Avaliar extensão para novos substratos (texto, EEG, rede neural) com base nos resultados atuais
- [ ] Documentar a progressão de versões (v1 → v2 → Interativo → Forense) para INPI e Crônica do Método
- [ ] **Scanner Topográfico 3D — extensão tridimensional** (16/09/2026)
    Hipótese Entrada 256: a Grade R é a projeção 2D de uma estrutura icosaédrica 3D já presente no sinal EcoBIP.
    Campo harmônico Alpha-Phi é esférico por definição (r=1 = superfície esférica); Scanner atual analisa apenas plano 2D.
    Próximo passo: executar EcoBIP com registro espectral passe a passe, analisar em 3 eixos (tempo × frequência × fase),
    verificar se rotação do ambiente euclidiano ocorre em passe específico e se projeção 2D do resultado 3D = Grade R.
    Se confirmado: identificar passe exato em que EcoBIP "firma o cubo" icosaédrico perpendicular ao plano de análise.
- [ ] **Experimento comparativo — exclusividade do φ na emergência da Grade R**
  Usar o Scanner Topográfico para inserir outras constantes matemáticas no lugar de φ e registrar o ângulo emergente:
  | Constante | Grade emergente? | θ resultante |
  |-----------|-----------------|--------------|
  | φ = 1,618... | ✓ Grade R | arctan(2) ≈ 63,43° |
  | e = 2,718... | ? | ? |
  | √2 = 1,414... | ? | ? |
  | π = 3,14... | ? | ? |
  Se apenas φ produz θ = arctan(2) como atrator estável, isso constitui argumento científico de exclusividade — blindagem da Patente de Invenção contra reivindicação independente por outro método. (16/09/2026)

**Nota:** o Scanner nasceu para inspecionar as 5 dobras do EcoBIP — e revelou a Grade R que não estava sendo buscada. É o exemplo mais direto de Descoberta Tipo III no projeto.

---

## CIENTÍFICO — Cadeia de 7 Estágios

| Estágio | Descrição | Status |
|---------|-----------|--------|
| 1 | Grade R no EcoBIP | ✓ Confirmado |
| 2 | Grade R no EEG (sintético) | ✓ Inicial |
| 3 | Grade R ↔ menor entropia (Shannon) | ✓ Substancialmente (14/09/2026) |
| 4 | Hardware real — validação EEG físico | ⏳ Requer laboratório |
| 5 | Replicação independente | ⏳ Requer parceiro institucional |
| 6 | Protocolo industrial | ⏳ Requer parceiro industrial |
| 7 | Publicação revisada por pares | ⏳ Requer etapas anteriores |

- [ ] **ESO φ-qualificada**: completar a métrica de energia sub-harmônica qualificada (torna Etapa 3 plenamente completa)

---

## FILOSÓFICO

### 6. Tratado sobre 137 — O Inteiro e a Constante
**Arquivo existente:** `MANIF_02/FILOSOFICA_alpha_inteiro_e_constante.md` (14/06/2026)
Enunciado original: *"O inteiro é o atrator. A constante é a entropia."*
- 137 (inteiro de 1/α): totalidade, expansão, estrutura
- ,035999... (decimal): detalhe, lupa, introspecção
- Conexão com palíndromo 729927, período 8, hexágono
- Agora também conecta à **Entrada 254** (Par Entrópico-Expansivo)
- [ ] Desenvolver como tratado filosófico — candidato a capítulo do artigo arXiv

### 7. Enunciados — Justiça: Ponto e Campo
*Registro de um fato (30/12/2026), sem ação: o arquivo abaixo traz no topo "LOCAL ONLY — não commitar", mas está **rastreado pelo git desde 14/06/2026**, na branch de trabalho (não está na `main`). O que fazer com isso é decisão do pesquisador.*
**Arquivo:** `agenda/enunciados_justica_campo_ponto.md` (08/06/2026)
Dois enunciados preservados em íntegra — não foram transformados em entradas do manifesto.
- Enunciado 1: justiça como observação de ponto vs. campo — expectativa imediata vs. coerência de contexto
- Enunciado 2: ruído como vírgula de erro — RLHF, campo observer, vale da estranheza
- [ ] Decidir: estruturar como entradas do manifesto ou reserva filosófica

### 8. Hipótese da Espiral Prima
*Nota (30/12/2026): o arquivo existe, e há uma ficha dela no rascunho do fichário da camada 2 (`Ponte/fundamentacao/fichario_camada2_prototipo.md`); a decisão de virar Entrada continua com o pesquisador.*
**Arquivo:** `MANIF_02/HIPOTESE_transversal_espiral_prima.md`
- [ ] Verificar status e decidir se merece entrada

---

## CHAVES — Status por arquivo

| Arquivo | Status | Pendência |
|---------|--------|-----------|
| `_CHAVES/GLOSSARIO.md` | ✓ Commitado | Atualizar com termos novos (item 5 acima) |
| `_CHAVES/INDICE.md` | ✓ Commitado | CHAVE 02 (proteção intelectual) em construção |
| `_CHAVES/BIBLIOGRAFIA.md` | ✓ Expansão contínua | — |
| `_CHAVES/09_Agente_Observador_Adaptativo.md` | ⚗ Desenvolvimento ativo | Conectar com Eco Adaptativo Holográfico |
| `_CHAVES/10_Ecologia_Cultural_Digital.md` | ⚗ Em revisão | Aguarda aprovação do autor |
| `MANIF_02/CATALOGO_INSTRUMENTOS.md` | ✓ Commitado | Atualizar com Scanner Topográfico e Medição Shannon |
| `MANIF_02/ORQUESTRACAO_ALPHA_PHI.md` | ✓ Commitado | Verificar se Eco Adaptativo Holográfico está incluído |

---

## ARTIGO PRINCIPIA

**Arquivo:** `_submissao/Principia_artigo.md`
**Destino:** UFSC — Principia (Revista de Epistemologia)
- [x] Seção 7 (mecanismo de tradução filosófica) — commitada em 27/08/2026 *(conferido em 30/12/2026: a seção 7 e a 7.5 existem em `_submissao/Principia_artigo.md`)*
- [ ] Integrar resultados da Medição Shannon (Etapa 3)
- [ ] Integrar Entrada 254 (Par Entrópico-Expansivo como método de Tradutibilidade)
- [ ] Revisão final antes de submissão

---

## ITENS DE 29 E 30/12/2026 *(propostos na revisão de 30/12/2026, a pedido do pesquisador)*

### 9. Atualizar o `CLAUDE.md`, a Diretriz e o Ponto de Retomada
- [ ] Incluir as Entradas 483 a 486, o item T56 e o índice "T1 a T56" (**depende do ok do pesquisador**)

### 10. EEAP: o que falta definir na Rede AP
- [ ] Definir **magnitude e coerência na Rede AP** (o ponto mais urgente)
- [ ] A linha C do método: a coerência por banda do EcoBIP e o Sépstro por casca da Rede AP

### 11. Tabela dos critérios (convencional → Rede AP)
- [ ] Feita no papel, na conversa de 30/12 (nove critérios do teste, com o que ocuparia o lugar de cada um na Rede AP e o estado); decidir se vai para o caderno do EEAP

### 12. Teste da orquestração no áudio
*Rodado e auditado em 29/12/2026. **O resultado ainda não foi declarado fiel pelo pesquisador; nenhum número entra aqui** (regra de resultados).*
- [ ] Segunda rodada: critério escrito antes, substratos novos, ablações do campo de forma (bandas de largura igual, ordem embaralhada, coerência uniforme, fase não preservada)

### 13. Esfera das bandas (artefato privado, versão 3)
- [ ] Aguardando a conferência no aparelho do pesquisador (se a esfera abre inteira e solta; o rodapé em três posições)

### 14. Caderno do EEAP: anotações ainda não feitas
- [ ] A linha B (as bandas em φ e as cascas), o par fase e amplitude avaliado pelos seis itens, e as camadas 0 a 4 do metaprocessador (observar, diagnosticar, escolher, calibrar, parar)

### 15. Rosenblatt
- [ ] Ler as fontes primárias (relatório de 1957, artigo de 1958, livro de 1962); ver o T52

---

## Revisão de 30/12/2026
Revisão a pedido do pesquisador, só no papel. **Conferido com evidência:** a seção 7 do artigo Principia (marcada); os termos do glossário (continuam ausentes); a ordem do fim do Manifesto 03. **Não pôde ser conferido daqui:** a visibilidade do repositório; o INPI; as verificações do GitHub; a ESO φ-qualificada. Nenhuma linha antiga foi apagada; houve uma única troca de caixa.

---

## NOTA DE CONTINUIDADE ENTRE SESSÕES

Esta agenda deve ser o **primeiro arquivo lido** no início de cada sessão.
Itens marcados `[ ]` são pendentes. Itens marcados `✓` são concluídos.

Novos conceitos nomeados nesta sessão (14/09/2026):
- **Crônica do Método** — Entrada 252
- **Par Entrópico-Expansivo / Forças Coadjuvantes** — Entrada 254
- **Destruição como Preservação** — Entrada 253 (digitalização destrutiva como sintoma de desalinhamento)

---

*Vitor Edson Delavi · Florianópolis · Sessão Good Morning · 14 de setembro de 2026*
