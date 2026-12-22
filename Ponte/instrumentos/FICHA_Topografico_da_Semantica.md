# Ficha do instrumento: Topográfico da Semântica (proposta de instrumento paralelo)

**Status:** **RASCUNHO** · proposta do pesquisador (Entrada 466, 22/12/2026), formulação do assistente a revisar.
**Estado de validação:** **não demonstrado** (nada foi construído nem testado; nenhum código e nenhum número).
**Origem:** a observação de que o Scanner Topográfico AP lê o **sinal digital** (o desenho que o sinal constrói no processamento), e a pergunta se seria possível um topográfico específico para a **semântica**, que mostrasse como os agrupamentos de palavras se referem a outras regiões (Entradas 463 a 466 e nota aditiva à 465).

## 1. Definição
Um instrumento **novo e paralelo** que observaria o **espaço dos significados**: a posição dos conceitos (frases ou palavras) como vetores normalizados, os aglomerados e os vazios, e a forma dos agrupamentos. Numa segunda etapa, observaria também o **caminho que um texto faz** por essas regiões, frase a frase (a trajetória), para chegar ao que a triangulação mede (expansão, contradição, terceiro valor).

**Não é o Scanner Topográfico AP.** Aquele observa **sinal** no campo esférico, é canônico (02/11/2026) e **não se altera** (`CANONICO_SALVAGUARDA/SCANNER_AP/`). Este observaria **significado**.

## 2. Entradas e saídas (proposta)
- **Entrada:** textos separados em frases; um ou mais modelos de vetores (para não depender das peculiaridades de um só).
- **Saída:** densidade por região da esfera; aglomerados e vazios; a forma dos agrupamentos; e, na segunda etapa, a trajetória do texto frase a frase.
- **Ponto a decidir:** o espaço dos vetores tem muitas dimensões; representá-lo numa esfera de três dimensões **perde informação**. Como representar fica em aberto. A regra dos 33.059 pontos vale para o Scanner AP; para este instrumento a decisão é nova.

## 3. Posição e movimento (Entrada 465)
- **Posição:** onde os conceitos ficam uns em relação aos outros (a semântica, matemática de pesos).
- **Movimento:** o que o texto faz por essas posições, na ordem (a triangulação). O que só existe na **ordem** do texto pode não aparecer numa nuvem de posições sem ordem; por isso a trajetória.
- A relação entre as duas camadas é **hipótese**; a nota aditiva à Entrada 465 propõe um segundo teste (as frases de uma triangulação ocupam regiões ou direções próprias?).

## 4. Controles e critério de falha (a escrever antes de qualquer teste)
- **Sorteio de controle:** conjuntos de frases do mesmo tamanho sorteados muitas vezes, para comparar com a organização observada.
- **Texto embaralhado:** como na Entrada 406, a estrutura deve depender da ordem.
- **Controle descritivo:** um texto sem conteúdo ético, como na Entrada 406.
- **Mais de um modelo de vetores.**
- **Textos de desenho e textos de teste separados** (método da Agenda da Ponte, 12/12/2026).
- **Falha:** o resultado é indistinguível dos sorteios.
- **Anisotropia:** os vetores tendem a não se distribuir de modo uniforme (de memória, a conferir); "regiões" podem ser artefato do modelo, e o controle deve cobrir isso.

## 5. Salvaguarda e regras
- O Scanner Topográfico AP, o ECO BEEP 880 e o campo esférico da Rede AP **não se alteram**; este instrumento seria um **teste paralelo**, que importa ou copia, nunca edita.
- **Regra de resultados:** nenhum código nem resultado sobe ao repositório antes do ciclo completo (previsão de êxito e de falha, execução, auditoria adversarial, síntese).
- **Estágio atual:** refinar o instrumento de tradução antes de instrumentalizar ou rodar testes numéricos; esta ficha é só desenho.

## 6. Relações
Entradas 406 (único canal testado), 415 (os cinco canais; a semântica é o segundo), 463, 464, 465 (e a nota aditiva) e 466; `FICHA_Desambiguador_de_Sentidos.md` (o sentido do termo por circunstância); `../AGENDA_PONTE.md` (o método antes dos textos, 12/12/2026).

## 7. Limites
Analogia de grau 1 até haver uma medida. Projetar muitas dimensões em três distorce. O instrumento mostraria uma **relação** entre posição e movimento, se houvesse, e não que a triangulação seja "outra frequência" de significado (isso seria interpretação, um degrau acima). O nome do instrumento é provisório.

---
*Rascunho · Florianópolis · 22 de dezembro de 2026*
