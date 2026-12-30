# 실전 예측 날마다 기록·채점

2026-12-30 현성님 요청으로 켰습니다. 한국 시간 매일 오전 10시 13분에 돌고, 그날까지 공개된 어제 가격으로 예측을 적고 때가 된 예측을 채점합니다. 운영 중인 사이트의 예측은 바꾸지 않습니다.

## 순서

1. **수집(회사 Mac)**. 클라우드에는 공공데이터포털 키가 없고 접속도 자주 끊겨서 Mac에서 받습니다. 원격 세션(폴더 `/Users/stecdev/orca/workspaces/farmprice/Remote-Session`)에 이렇게 시킵니다.

   > `cd /Users/stecdev/Desktop/workspace/personal_project/farmprice` 에서
   > `uv run --no-project --python .venv/bin/python --with numpy --with pandas --with requests python data/live_code/scripts/research/r12/collect12.py --out data/live_input --days 10` 을 돌립니다. ok가 false인 원천이 있으면 2분 뒤 한 번만 다시 돌립니다. 키는 찍지 않습니다. 나온 `live_input_YYYYMMDD.json`을 드라이브 `팜프라이스 수집 데이터/live_input/`에 복사하고 크기와 상태를 알립니다. 체크아웃·커밋·다른 파일은 건드리지 않습니다.

2. **내려받기**. 드라이브 `live_input` 폴더의 오늘 파일을 `/mnt/project-files/data/processed/live-daily/input/`에 둡니다.
3. **예측·기록·채점**.

   ```bash
   . /home/user/venv/bin/activate
   python scripts/research/r12/daily12.py run --input <파일> --limit 300   # 끝 코드 3이면 같은 명령을 다시(이어서 함). 0 정상, 2 일부 실패
   python scripts/research/r12/daily12.py report
   python scripts/research/r12/daily12.py save
   ```

4. **보고**. 새 기록 수와 기준일, 새 채점, 성적, 실패한 단계를 알립니다.

전체 계산은 12~15분입니다. 새 가격이 없는 날은 예측 번호가 같아 새 줄이 생기지 않습니다.

## 성적으로 세는 것

채점은 13차의 통합 채점기 `scripts/research/r13/live13.py`(브랜치 `claude/project-thread-1ri41e`, 커밋 `a9d91fe`)를 씁니다. 13차 원장(`w/r13/live/forecasts.jsonl`, 132줄)도 읽습니다. 13차 경보 가운데 발행일 당일이 기간에 든 것은 원장에 순수 미래로 적혀 있어도 `report`가 일부 관측으로 세고, 경보 성적은 날 기준으로 적습니다. 13차의 새 예측 기록(매월 23일)은 현성님이 승인하기 전에는 넣지 않습니다. `state`가 공식이고 `primary`가 참이며 `status`가 순수 미래인 줄만 성적입니다. 나머지는 잠정이거나 되짚기라서 보고에서 그렇게 밝힙니다. 같은 목표일의 예측은 서로 독립이 아니므로 목표 끝날의 가짓수를 함께 적습니다.

`live12.py score`는 더 쓰지 않습니다. 4차의 7일·30일 평균 등을 하루 가격으로 채점했고, 행동과 위험을 채점하지 않았습니다. 그때 적은 `scores.jsonl` 58줄은 지우지 않고 남겨 두었습니다.

## 원장과 보관

- 실전 폴더 `/home/user/live`(연구 폴더 `/home/user/w`는 읽기만 함). 원장은 모두 덧붙이기만 하고 해시 사슬로 검사합니다.
- `/mnt/project-files/data/processed/live-daily/`에 원장 세 개, 날마다의 단계 결과, 상태 묶음을 둡니다. 보관본이 지금 원장의 앞부분이 아니면 `save`가 덮어쓰지 않고 멈춥니다.
- 원장은 저장소와 드라이브에 올리지 않습니다.

## 컴퓨터가 새로 만들어졌을 때

1. 파이썬 3.13 가상환경 `/home/user/venv`, `/home/user/pfn`을 `live-daily/env/{venv,pfn}.txt`의 버전으로 만듭니다(farmprice는 이 저장소를 `-e`로). TabPFN 가중치는 처음 돌 때 huggingface.co에서 받습니다.
2. `git worktree add --detach /home/user/r13wt a9d91fe`
3. `python scripts/research/r12/daily12.py restore`

## 알려진 한계

- 엔진은 발행일 당일의 값을 쓰지 않습니다. 오전에 돌리면 어제 값까지 씁니다.
- 12차 재료 하나라도 실패하면 그날의 12차 기록은 하지 않습니다. 10차 기록과 채점은 계속합니다.
- 가락시장 반입량과 소매가는 날마다 갱신하지 않아, 산지 출하와 소매상 행동 예측은 새로 생기지 않습니다. 농가의 경매 출하 예측은 갱신됩니다. 위험 모델의 물량 특징도 비어 있는 채로 들어갑니다.
- 부분육 가격(다봄)은 자동으로 받지 않으므로 부분육 채점은 기다립니다.
- 10차 모델은 해가 바뀌면 첫 실행 때 한 번 다시 배웁니다(정해 둔 주기).
- 첫 시험 실행(2026-12-30 19:24)은 경매가 없던 날의 빈 줄 때문에 축산 새 값을 못 읽어, 코드를 고치고 처음부터 다시 돌렸습니다. 시험 폴더는 원장에 넣지 않았습니다.
