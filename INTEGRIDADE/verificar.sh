#!/bin/bash
# Verificação de integridade dos manifestos e dos canônicos. SOMENTE LEITURA: nunca escreve nos arquivos protegidos.
# Uso: bash INTEGRIDADE/verificar.sh            (relatório completo)
#      bash INTEGRIDADE/verificar.sh --rapido    (uma linha)
#      ROOT=/pasta/copia bash INTEGRIDADE/verificar.sh   (testa uma cópia, nunca o original)
set -u
AQUI="$(cd "$(dirname "$0")" && pwd)"
ROOT="${ROOT:-$(cd "$AQUI/.." && pwd)}"
BASE="$AQUI/BASE.sha256"; ENT="$AQUI/ENTRADAS.txt"; BASEV="$AQUI/BASE_V.md"
V="MANIF_05/MANIFESTO_FILOSOFICO_TECNICO_CIENTIFICO_ALPHAPHI_V.md"
RAPIDO=0; [ "${1:-}" = "--rapido" ] && RAPIDO=1
falhas=(); ok_arq=0
# 1) hashes (grupos A, B e C): o conteúdo da base vem de INTEGRIDADE; os arquivos, de ROOT
while read -r h arq; do
  case "$h" in ''|\#*) continue;; esac
  alvo="$ROOT/$arq"
  # os arquivos de controle (grupo C) são sempre lidos da pasta INTEGRIDADE original
  case "$arq" in INTEGRIDADE/*) alvo="$AQUI/${arq#INTEGRIDADE/}";; esac
  if [ ! -f "$alvo" ]; then falhas+=("AUSENTE: $arq"); continue; fi
  atual="$(sha256sum "$alvo" | cut -d' ' -f1)"
  if [ "$atual" != "$h" ]; then falhas+=("ALTERADO (hash difere): $arq"); else ok_arq=$((ok_arq+1)); fi
done < "$BASE"
# 2) Entradas: nenhuma Entrada da base pode ter sumido
ent_ok=0
while IFS='|' read -r arq nums; do
  case "$arq" in ''|\#*) continue;; esac
  alvo="$ROOT/$arq"
  if [ ! -f "$alvo" ]; then continue; fi
  atuais="$(grep -E -o '^#{1,6} Entrada [0-9]+' "$alvo" | grep -E -o '[0-9]+$' | sort -n -u)"
  base="$(echo "$nums" | tr ',' '\n' | sort -n -u)"
  sumidas="$(comm -23 <(echo "$base") <(echo "$atuais") | tr '\n' ' ')"
  if [ -n "${sumidas// }" ]; then falhas+=("ENTRADA(S) AUSENTE(S) em $arq: $sumidas"); else ent_ok=$((ent_ok+1)); fi
done < "$ENT"
# 3) Manifesto 05 (ativo): só acrescentar; linha da base removida ou alterada é acusada
v05="não encontrado"
if [ -f "$ROOT/$V" ]; then
  removidas="$(diff "$BASEV" "$ROOT/$V" | grep -c '^< ' || true)"
  if [ "$removidas" != "0" ]; then falhas+=("MANIF_05: $removidas linha(s) da base removida(s) ou alterada(s)"); v05="$removidas removida(s)"; else v05="só acréscimos"; fi
else falhas+=("AUSENTE: $V"); fi
# relatório
if [ ${#falhas[@]} -eq 0 ]; then
  msg="Integridade: OK ($ok_arq arquivos conferidos por hash; Entradas de $ent_ok manifestos presentes; Manifesto 05: $v05)"
  echo "$msg"; exit 0
else
  if [ $RAPIDO -eq 1 ]; then echo "Integridade: DIVERGE (${#falhas[@]} problema(s)): ${falhas[0]}"; else
    echo "Integridade: DIVERGE (${#falhas[@]} problema(s))"; for f in "${falhas[@]}"; do echo " - $f"; done
    echo "Não apague nem 'conserte' às pressas: avise o pesquisador (ver INTEGRIDADE/README.md)."; fi
  exit 1
fi
