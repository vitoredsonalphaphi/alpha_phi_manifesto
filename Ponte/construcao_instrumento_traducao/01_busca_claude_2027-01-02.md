# 01. A busca do assistente (Claude), 02/01/2027

**Pergunta que orientou a busca:** como achar, numa **narrativa**, uma **distribuição de valores sobre um eixo ordenado por escala**, com uma **medida de coerência**, que possa ser comparada com o campo harmônico do áudio (o "valor de forma").
**Como foi feita:** cinco buscas na web, **só com termos genéricos**, sem nenhum dado do projeto. **As fontes foram lidas apenas nos resumos que a busca devolveu**, e não abertas; os detalhes abaixo são **a conferir**. Nenhum número dos resumos foi copiado.
**Estatuto:** material de trabalho, grau 1, **sem veredito**.

---

## 1. Arcos emocionais das histórias
- **O que a busca confirmou:** Reagan e colegas (2016) deslizam uma janela pelo texto, medem o sentimento em cada janela e obtêm uma **curva ao longo da história**. Relatam que poucas formas básicas dominam (seis, no título do artigo), a partir de livros do Projeto Gutenberg.
- **O que não confirmou:** que o método de decomposição tenha sido o SVD (os resumos só citam decomposição de matrizes, aprendizado supervisionado e não supervisionado). As contagens de livros diferem entre versões do artigo.
- **Ligação com a pergunta:** é o candidato mais direto a uma **forma extraída de uma narrativa** (eixo: a posição no texto; valor: o sentimento). Fica perto da **curva de tensão** do projeto (Entrada 407).
- **Fontes:** [EPJ Data Science, 2016](https://link.springer.com/10.1140/epjds/s13688-016-0093-1) · [arXiv 1606.07772](https://arxiv.org/abs/1606.07772v3) · [arXiv 1712.06163, "Towards a science of human stories"](https://arxiv.org/pdf/1712.06163).

## 2. O texto tratado como sinal
- **O que confirmou:** Montemurro e Pury (2002) transformam um texto numa **série** (as palavras por posto de frequência) e usam **análise de espectro** e o expoente de Hurst; relatam **correlações de longo alcance**. Há desdobramentos com o comprimento das sentenças.
- **Um cuidado importante:** um estudo de **2025** questiona se isso é propriedade real da linguagem ou efeito da pontuação. **Não foi encontrada** nenhuma refutação ou confirmação posterior do resultado de 2002.
- **Ligação:** é o caminho **mais literal** para um "campo harmônico" de texto (o espectro de uma série de palavras) e o que **mais se parece com o EcoBIP**. Por isso é o que mais exige a **regra de pré-tradução**: a "frequência" aqui seria de **sequência**, e não de áudio.
- **Fontes:** [arXiv cond-mat/0201139](https://arxiv.org/abs/cond-mat/0201139) · [correlações em textos narrativos](https://arxiv.org/pdf/1412.8319) · [multifractais em comprimento de sentenças](https://arxiv.org/pdf/1212.3171) · [crítica de 2025](https://arxiv.org/pdf/2508.19782).

## 3. Perfis morais em texto
- **O que confirmou:** existem **dicionários da Teoria das Fundações Morais** (o original, o estendido e outros) e um trabalho de 2025 que a aplica a **narrativas**, com um método centrado nos personagens e com modelos de linguagem. Uma crítica diz que os dicionários são pouco consistentes entre domínios.
- **O que não foi achado:** um estudo específico da distribuição de categorias morais em contos ou romances.
- **Ligação:** dá uma **distribuição sobre categorias**, mas as categorias **não têm eixo ordenado por escala**. Serviria ao lado **ético** (o que a narrativa carrega), e não à forma.
- **Fontes:** [EMNLP 2025](https://aclanthology.org/2025.emnlp-main.1449/) · [eMFD, Springer](https://link.springer.com/article/10.3758%2Fs13428-020-01433-0).

## 4. Tensão e resolução na música
- **O que confirmou:** o **modelo de tensão tonal de Lerdahl** se correlaciona com a tensão relatada por ouvintes, e há versões computacionais (por exemplo, o **vetor de intervalos tonais**, obtido por **Fourier sobre o cromagrama**, e modelos de espiral).
- **Limites:** o modelo é da tradição tonal ocidental, e o componente de atração melódica não teve apoio empírico. **Não foi encontrada** fonte direta sobre "tensão narrativa" como medida computacional.
- **Ligação:** é o parente mais próximo do **EcoBIP do lado da música**: tensão como **distribuição**, com Fourier. Serve de modelo de **como se constrói** uma medida de tensão, mas não responde a parte narrativa.
- **Fontes:** [modelo computacional de tensão tonal](https://pmc.ncbi.nlm.nih.gov/articles/PMC7712964/) · [Tonal Pitch Space](https://academic.oup.com/book/32497) · [vetor de intervalos tonais, arXiv 2511.19342](https://arxiv.org/pdf/2511.19342v1).

## 5. O quadrado semiótico de Greimas
- **O que confirmou:** quatro termos ligados por **contradição, contrariedade e implicação**, a partir de uma oposição binária; Greimas o usou na estrutura profunda da narrativa.
- **Limites ditos nas fontes:** o quadrado define **relações** e não o conteúdo dos termos, e é **atemporal**; a crítica diz que pode reduzir o texto a um sentido só.
- **Ligação:** parente da **triangulação** (e + x + t = 1), mas de **lógica**, e não de distribuição. Boa para pensar as **oposições** da ética, e fraca para a forma com eixo de escala.
- **Fontes:** [Semiotic square (Wikipedia)](https://en.wikipedia.org/wiki/Semiotic_square) · [Greimas, introdução](https://english.fju.edu.tw/lctd/asp/theory/theorists/19/introduction.htm) · [ensaio da Glasgow Review](https://www.gla.ac.uk/schools/critical/aboutus/resources/stella/projects/glasgowreview/issue3-rulewicz/).

---

## Leitura do assistente (grau 1, sem veredito)
- Para **"uma distribuição sobre um eixo ordenado, com coerência"**, os mais próximos são **(1)**, a curva ao longo da história, e **(2)**, o espectro da série de palavras. O **(2)** tem a **forma mais parecida com a do áudio**.
- **(3)** e **(5)** dizem **o que** a narrativa carrega (categorias e oposições), e **(4)** é um modelo de **como se mede tensão**. Eles se complementam; nenhum resolve sozinho "a referência estética da ética".
- **Nenhuma fonte liga isso ao consenso ético.** Essa ligação é a tradução que o projeto quer fazer, e é o que falta.

*Assinado: Claude, assistente. 2 de janeiro de 2027.*
