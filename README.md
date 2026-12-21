# FarmPrice (팜프라이스)

과거 시세·재배면적·기상 데이터를 모아 내년 농작물 시세를 예측하는 프로젝트입니다.
도매가(aT 경락가)와 소매가(KAMIS)를 함께 보여주는 것이 목표이고, 파일럿 품목은 **양파**와 **마늘**입니다.

지금 단계는 **데이터 수집 뼈대**입니다. 인증키 없이도 `--dry-run`으로 보낼 요청을 확인할 수 있고,
키를 넣으면 같은 명령으로 실제 수집이 됩니다.

## 설치

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # 인증키 입력
```

## 사용법

```bash
farmprice sources      # 소스 목록과 키 설정 상태

# 키 없이 요청만 확인
farmprice collect -s all -i onion --start 2024-01-01 --end 2024-12-31 --dry-run

# 실제 수집 → data/raw/{source}/{item}/{start}_{end}.jsonl
farmprice collect -s kamis_retail -i garlic --start 2015-01-01 --end 2025-12-31
```

`-i`는 `onion`, `garlic`, `all` 중 하나입니다.

## 데이터 소스

| source | 내용 | 필요한 키 | 상태 |
|---|---|---|---|
| `kamis_retail` | KAMIS 소매가 (기간별 품목 가격) | `KAMIS_CERT_KEY`, `KAMIS_CERT_ID` | 구현 |
| `kamis_wholesale` | KAMIS 도매가 | 위와 같음 | 구현 |
| `at_auction` | aT 공영도매시장 실시간 경매정보 ([15141808](https://www.data.go.kr/data/15141808/openapi.do)) | `DATA_GO_KR_SERVICE_KEY` | 구현, 실제 수집 확인 (최근 약 1~2개월만 조회됨) |
| `settlement` | 도매시장 정산 가격 정보 ([15140583](https://www.data.go.kr/data/15140583/openapi.do)) | `DATA_GO_KR_SERVICE_KEY` | 활용신청 후 명세 확인 필요 |
| `auction_standard` | 도매시장 경락가격 표준데이터 ([15029181](https://www.data.go.kr/data/15029181/standard.do)) | `DATA_GO_KR_SERVICE_KEY` | 활용신청 후 명세 확인 필요 |
| `garak` | 서울 가락시장 경락가 ([15004517](https://www.data.go.kr/data/15004517/openapi.do)) | `DATA_GO_KR_SERVICE_KEY` | 활용신청 후 명세 확인 필요 |
| `asos` | 기상청 ASOS 일자료, 주산지 지점 ([15059093](https://www.data.go.kr/data/15059093/openapi.do)) | `DATA_GO_KR_SERVICE_KEY` | 구현, 실제 수집 확인 |
| `kosis_area` | KOSIS 재배면적·생산량 | `KOSIS_API_KEY` | 통계표 ID 확정 필요 |

## 실제 수집에서 확인한 것 (2026-12-21)

- **aT 실시간 경매정보**는 `.../katRealTime2/trades2`로 호출합니다. 최근 약 1~2개월만 조회되고, 2026-09 이전 날짜는 0건입니다.
  그래서 장기 이력은 이 API로는 못 모읍니다. 매일 돌려 쌓는 용도로 쓰고, 과거 이력은 정산가격(15140583)이나 KAMIS로 채웁니다.
- 경매 1건이 레코드 1건입니다. 2026-12-18 하루에 양파 902건, 마늘 416건이었습니다.
  `scsbd_prc`는 포장 단위당 낙찰가라서 kg당 가격은 `scsbd_prc / unit_qty`(단위가 kg일 때)로 계산합니다.
  양파 kg당 중앙값은 약 1,333원이었습니다. 수입 양파(`gds_sclsf_nm = 양파(수입)`)도 섞여 있어 정제 단계에서 나눠야 합니다.
- 품목 분류: 조미채소류 `gds_lclsf_cd=12`, 양파 `gds_mclsf_cd=01`, 마늘 `gds_mclsf_cd=09`.
- 서버가 자주 연결을 끊고 느립니다. 수집기는 네트워크 오류를 최대 5회 다시 시도합니다.
- 실제 응답 예시는 `tests/fixtures/`에 있습니다.

## 키를 받은 뒤 할 일

1. `src/farmprice/items.py`에서 `# 확인 필요` 표시된 KAMIS 품종·등급 코드를 검증합니다.
2. `src/farmprice/collectors/kosis.py`의 `KOSIS_TABLES`에 양파·마늘 재배면적 통계표 ID를 채웁니다.
3. `src/farmprice/collectors/pending.py`의 세 소스를 공개된 명세대로 구현합니다.
4. KAMIS 키를 받으면 짧은 기간으로 실제 수집을 한 번 돌려 응답 필드를 확인합니다.

## 구조

```
src/farmprice/
  config.py         환경변수(인증키) 읽기
  items.py          품목별 소스 코드, 주산지 기상 지점
  httpclient.py     재시도, 키 마스킹
  storage.py        원본 JSONL 저장
  cli.py            명령줄
  collectors/       소스별 수집기 (base.py가 페이지 넘김·dry-run 담당)
tests/              실제 호출 없이 가짜 세션으로 검증
```

## 테스트

```bash
pytest
```
