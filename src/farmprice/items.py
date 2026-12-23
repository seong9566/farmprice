"""파일럿 품목(양파·마늘)과 소스별 코드.

코드 값 중 `# 확인 필요`가 붙은 것은 키 발급 후 각 기관의 코드 조회 API로
검증해야 한다. 틀린 코드는 빈 응답으로 돌아오므로 첫 실제 수집 때 바로 드러난다.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class KamisCode:
    category: str  # p_itemcategorycode (200 = 채소류)
    item: str  # p_itemcode
    kind: str  # p_kindcode
    retail_rank: str = "04"  # 소매 등급 (04 = 상품)
    wholesale_rank: str = "04"  # 도매 등급 (04 = 상품)  # 확인 필요


@dataclass(frozen=True)
class Item:
    key: str  # 내부 식별자 (onion, garlic, beef, pork)
    name: str  # 한글명
    kamis: KamisCode | None = None
    # crop(농산물), livestock(축산물), bulb(월별 가격만 받는 통마늘). 수집기는 지원하는 kind만 받는다.
    kind: str = "crop"
    # 관세청 수출입실적 HS 코드(앞자리). 수입 물량·단가 추적용.
    hs_codes: tuple[str, ...] = field(default_factory=tuple)
    # aT 소매가격(공공데이터포털 15156065)의 (부류, 품목) 코드. 비우면 kamis 코드를 쓴다.
    retail_codes: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    # 축산물품질평가원 축종코드 (소 4301, 돼지 4304)
    ekape_kind: str | None = None
    # 행안부 가축사육업 인허가의 주사육업종(PRMN_LSFBIZ_SPECS) 값
    farm_specs: tuple[str, ...] = field(default_factory=tuple)
    # aT 표준코드의 품목 분류 (대/중). 실시간 경매정보 필터에 쓴다.
    at_lclsf: str | None = None
    at_mclsf: str | None = None
    # 농림축산식품 공공데이터포털 품목 대/중분류 코드 (2026-12 실제 응답으로 확인)
    mafra_large: str | None = None
    mafra_mid: str | None = None
    # 주산지 ASOS 지점번호. 생육기 기상을 공급 변수로 쓴다.
    asos_stations: tuple[str, ...] = field(default_factory=tuple)
    # 농진청 농업기상 관측지점명 검색어(주산지 시군). 하루 호출 한도 때문에 3곳 안팎으로 둔다.
    agri_weather_areas: tuple[str, ...] = field(default_factory=tuple)


ITEMS: dict[str, Item] = {
    "onion": Item(
        key="onion",
        name="양파",
        kamis=KamisCode(category="200", item="245", kind="00"),  # 확인 필요: kind
        # 신선 070310, 냉동 0710801000, 건조 071220, 초산조제 2001909070 (2024년 냉동 수입이 신선의 약 1/6)
        hs_codes=("070310", "0710801000", "071220", "2001909070"),
        at_lclsf="12",  # 조미채소류 (2026-12 실제 응답으로 확인)
        at_mclsf="01",  # 양파
        mafra_large="12",
        mafra_mid="01",
        agri_weather_areas=("무안", "창녕", "함평"),
        asos_stations=(
            "165",  # 목포 (무안·신안 인근)
            "261",  # 해남
            "285",  # 합천 (창녕 인근)
            "288",  # 밀양
        ),
    ),
    "garlic": Item(
        key="garlic",
        name="마늘",
        kamis=KamisCode(category="200", item="258", kind="01"),  # 깐마늘(국산), 확인 필요
        # 신선 070320, 냉동 0710802000, 일시저장 0711901000, 건조 0712901000, 초산조제 2001909060
        # 2024년 수입량: 냉동 4만 톤 vs 신선 460톤. 마늘 수입은 냉동이 대부분이다.
        hs_codes=("070320", "0710802000", "0711901000", "0712901000", "2001909060"),
        at_lclsf="12",  # 조미채소류
        at_mclsf="09",  # 마늘
        mafra_large="12",
        mafra_mid="09",
        agri_weather_areas=("의성", "고흥", "창녕"),
        asos_stations=(
            "278",  # 의성
            "262",  # 고흥
            "189",  # 서귀포 (제주 남부)
            "285",  # 합천
        ),
    ),
    # 통마늘. aT 품목 이름은 피마늘이다(2026-12 실제 응답으로 확인). 재배면적·수입량은 마늘(garlic) 것을 같이 쓴다.
    "garlic_bulb": Item(
        key="garlic_bulb",
        name="통마늘",
        kind="bulb",
        retail_codes=(("200", "244"),),
    ),
    # 과일은 aT 월별 가격과 KOSIS 생산량만 받는다 (코드는 2026-12 실제 응답으로 확인).
    "apple": Item(key="apple", name="사과", kind="fruit", retail_codes=(("400", "411"),)),
    "pear": Item(key="pear", name="배", kind="fruit", retail_codes=(("400", "412"),)),
    # 축산물: 지금은 관세청 수입 실적만 받는다. 사육두수·경락가는 docs/data-sources.md 참고.
    "beef": Item(
        key="beef",
        name="쇠고기",
        kind="livestock",
        hs_codes=("0201", "0202"),  # 신선·냉장 / 냉동
        ekape_kind="4301",
        farm_specs=("한우", "육우"),
        retail_codes=(("500", "4301"), ("500", "4401")),  # 국산 소, 수입 소고기 (2026-12 실제 응답으로 확인)
    ),
    "pork": Item(
        key="pork",
        name="돼지고기",
        kind="livestock",
        hs_codes=("0203",),  # 신선·냉장·냉동
        ekape_kind="4304",
        farm_specs=("돼지",),
        retail_codes=(("500", "4304"), ("500", "4402")),  # 국산 돼지, 수입 돼지고기
    ),
}


def get_item(key: str) -> Item:
    try:
        return ITEMS[key]
    except KeyError:
        valid = ", ".join(ITEMS)
        raise ValueError(f"알 수 없는 품목 '{key}'. 사용 가능: {valid}") from None
