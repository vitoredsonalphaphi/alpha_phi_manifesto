# Integridade dos manifestos

**Para que serve.** Proteger o que já está registrado. Esta pasta guarda a "impressão digital" (SHA-256) dos manifestos e dos arquivos canônicos, a lista das Entradas de cada um e uma cópia-base do Manifesto 05, e um verificador que **só lê**: ele nunca escreve nos arquivos protegidos.

**Base:** 28 de dezembro de 2026 (o commit está em `BASE_COMMIT.txt`).

## O que é protegido
- **Grupo A (congelados):** Manifestos I, II, III e IV, e os compilados do 02 e do 03. Qualquer letra diferente muda o hash.
- **Grupo B (canônicos):** tudo em `CANONICO_SALVAGUARDA/` (ECO BEEP 880 e Scanner AP) e `REDE_AP/CANONICO_CampoEsferico_v1.md`. O projeto os declara intocáveis.
- **Entradas:** nenhuma Entrada listada em `ENTRADAS.txt` pode sumir de nenhum manifesto.
- **Manifesto 05 (ativo):** pode **crescer livremente**, mas nenhuma linha da base (`BASE_V.md`) pode ser removida ou alterada.
- **Grupo C:** os próprios arquivos de controle (`BASE_V.md`, `ENTRADAS.txt`).

## Como rodar
```
bash INTEGRIDADE/verificar.sh            # relatório completo
bash INTEGRIDADE/verificar.sh --rapido   # uma linha
ROOT=/pasta/de/uma/copia bash INTEGRIDADE/verificar.sh   # testa uma cópia, nunca o original
```
Resultado: `OK` (código de saída 0) ou `DIVERGE` (código 1), com o arquivo e o motivo.

## Se divergir
1. **Não apague nem "conserte" às pressas.**
2. Veja o que mudou com `git log -p -- <arquivo>` e `git diff`.
3. Avise o pesquisador. O Git é a fonte da verdade, e o histórico guarda o que existia.
4. Se a mudança foi **legítima e pedida por ele** (por exemplo, a retirada de uma Entrada a pedido dele), ela vira **nova base**: atualizar `BASE.sha256` (e `ENTRADAS.txt` e `BASE_V.md`, se for o caso) **somente com o ok do pesquisador**, e registrar a data e o motivo em `LOG.md`.

## Limites
- A verificação **detecta** mudança; ela **não sabe se foi legítima**.
- Protege **a partir da base**. Para o passado vale a história do Git (parte dela tem remoções deliberadas, em geral a pedido do pesquisador).
- Quem tiver acesso de escrita poderia mudar também a base; por isso o histórico do Git e o aviso automático do GitHub (ver `.github/workflows/integridade.yml`) fazem parte da proteção.
- A verificação **agendada diária** está ativa desde 29/12/2026: o fluxo `.github/workflows/integridade-diaria.yml` está na `main` (o GitHub só roda tarefas agendadas a partir dela), roda todo dia às 09:17 UTC, faz o checkout desta branch e executa o `verificar.sh`. Pode ser disparada à mão na aba Actions ("Run workflow"). O GitHub pode desativar tarefas agendadas depois de 60 dias sem atividade no repositório.
