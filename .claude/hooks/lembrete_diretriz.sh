#!/bin/bash
# Lembrete de início de sessão (também depois de compactar). Só imprime; não altera nada.
set -euo pipefail
cd "${CLAUDE_PROJECT_DIR:-.}"
ultima="$(grep -h -o '^## Entrada [0-9]\+' MANIF_04/*.md MANIF_05/*.md 2>/dev/null | grep -o '[0-9]\+' | sort -n | tail -1 || true)"
atual="$(ls -d MANIF_0[0-9] 2>/dev/null | tail -1 || true)"
dir="$(grep -m1 -o 'Última atualização:\*\* [0-9/]\+' DIRETRIZ_PROGRAMA_ALPHAPHI.md 2>/dev/null | tr -d '*' || true)"
tponte="$(grep -o '\bT[0-9]\+\b' Ponte/AGENDA_PONTE.md 2>/dev/null | sort -V | tail -1 || true)"
trede="$(grep -o '\bT[0-9]\+\b' agenda/REDE_AP.md 2>/dev/null | sort -V | tail -1 || true)"
integ="$(bash INTEGRIDADE/verificar.sh --rapido 2>&1 || true)"
cat <<EOF
LEMBRETE DE INÍCIO DE SESSÃO (hook do repositório; fonte: CLAUDE.md)
1. ANTES de qualquer tarefa, ler DIRETRIZ_PROGRAMA_ALPHAPHI.md e Ponte/PONTO_DE_RETOMADA.md, mesmo que a sessão tenha sido compactada.
2. Dizer em cinco linhas o estágio atual e a finalidade do que está em curso, para o pesquisador conferir.
3. Última Entrada registrada: ${ultima:-?}. Manifesto de maior número: ${atual:-?} (as Entradas novas vão para ele, a partir da 477; o CLAUDE.md ainda cita o 04, a atualizar com o ok do pesquisador). Diretriz: ${dir:-?}. Se a Diretriz for anterior à última Entrada, reconstruir o intervalo (títulos das Entradas e as agendas) antes de trabalhar.
4. AGENDAS (consultar o índice e os itens abertos antes de trabalhar nesses assuntos): Ponte/AGENDA_PONTE.md (o instrumento de tradução; maior item numerado: ${tponte:-?}) e agenda/REDE_AP.md (a construção da Rede AP; maior item numerado: ${trede:-?}).
5. "Enunciado e estruturação" = o formato da Entrada: I. enunciado do pesquisador (palavras dele, íntegras, revistas só na forma); II. estruturação do assistente (graus, ligações, limites). No livro, o mesmo enunciado e a mesma estruturação. Quando ele escreve isso (ou "registra"), é pedido de registro, não rótulo opcional.
6. Stand-by: nada vira Entrada nem commit sem pedido expresso. Mostrar rascunhos antes de registrar. Só adição nos manifestos; originais e canônicos não se alteram. Regra de resultados: nenhum número sem código executado na sessão.
7. ${integ:-Integridade: verificador não encontrado}
EOF
