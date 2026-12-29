#!/usr/bin/env bash
# 하루 한 번 돌리는 전체 과정: 수집 → 검사 → (해마다) 재학습 → 예측 → 기록 → 채점 → 감시 → 서비스 파일.
#   FARMPRICE_HOME=<상태 폴더> FARMPRICE_START=<시작 자료 폴더> DATA_GO_KR_SERVICE_KEY=... scripts/research/r10/daily.sh [engine10 run의 옵션]
# 상태 폴더가 비어 있으면 시작 자료(setup10.py가 만든 baseline, history)로 먼저 채운다. 끝 코드: 0 정상, 1 예측을 못 냄, 2 일부 실패, 3 성능 저하 또는 주요 품목 중단.
set -u
here="$(cd "$(dirname "$0")" && pwd)"
py="${PYTHON:-python3}"
: "${FARMPRICE_HOME:?상태 폴더를 정한다}"
if [ ! -d "$FARMPRICE_HOME/baseline" ]; then
  : "${FARMPRICE_START:?처음에는 시작 자료 폴더가 필요하다}"
  "$py" -W ignore "$here/engine10.py" init --home "$FARMPRICE_HOME" --baseline "$FARMPRICE_START/baseline" --history "$FARMPRICE_START/history" || exit 1
fi
mkdir -p "$FARMPRICE_HOME/log"
log="$FARMPRICE_HOME/log/$(date +%Y%m%d_%H%M%S).log"
"$py" -W ignore "$here/engine10.py" run --home "$FARMPRICE_HOME" "$@" >"$log" 2>&1
code=$?
tail -n 40 "$log"
echo "끝 코드 $code, 기록 $log"
exit $code
