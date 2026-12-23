from datetime import date

import pytest

from conftest import FakeResponse, FakeSession
from farmprice.collectors import COLLECTORS, NotReadyError
from farmprice.collectors.asos import AsosCollector
from farmprice.collectors.at_auction import AtAuctionCollector
from farmprice.collectors.base import data_go_kr_items, year_chunks
from farmprice.collectors.kamis import KamisRetailCollector, KamisWholesaleCollector
from farmprice.collectors.kosis import KosisCollector
from farmprice.config import MissingKeyError
from farmprice.items import ITEMS

ONION = ITEMS["onion"]
GARLIC = ITEMS["garlic"]


def dgk_page(items, total):
    return {
        "response": {
            "header": {"resultCode": "00", "resultMsg": "NORMAL SERVICE."},
            "body": {"items": {"item": items}, "totalCount": total},
        }
    }


def test_year_chunks_split_on_year_boundary():
    assert year_chunks(date(2023, 11, 1), date(2025, 2, 1)) == [
        (date(2023, 11, 1), date(2023, 12, 31)),
        (date(2024, 1, 1), date(2024, 12, 31)),
        (date(2025, 1, 1), date(2025, 2, 1)),
    ]
    with pytest.raises(ValueError):
        year_chunks(date(2025, 1, 2), date(2025, 1, 1))


def test_data_go_kr_items_handles_single_item_and_no_data():
    assert data_go_kr_items(dgk_page({"a": 1}, 1)) == ([{"a": 1}], 1)
    no_data = {"response": {"header": {"resultCode": "03"}, "body": {}}}
    assert data_go_kr_items(no_data) == ([], 0)
    with pytest.raises(RuntimeError):
        data_go_kr_items({"response": {"header": {"resultCode": "30", "resultMsg": "KEY"}}})


def test_plan_works_without_keys(no_key_settings):
    for cls in (KamisRetailCollector, AtAuctionCollector, AsosCollector):
        reqs = cls(no_key_settings).plan(ONION, date(2024, 1, 1), date(2024, 1, 3))
        assert reqs


def test_collect_requires_keys(no_key_settings):
    with pytest.raises(MissingKeyError):
        KamisRetailCollector(no_key_settings).collect(ONION, date(2024, 1, 1), date(2024, 1, 2))


def test_secret_params_are_masked(settings):
    req = KamisRetailCollector(settings).plan(ONION, date(2024, 1, 1), date(2024, 1, 2))[0]
    assert "KK" not in req.display()
    assert "p_cert_key=%2A%2A%2A" in req.display()


def test_kamis_retail_vs_wholesale_and_parse(settings):
    r = KamisRetailCollector(settings).plan(GARLIC, date(2020, 1, 1), date(2021, 6, 30))
    w = KamisWholesaleCollector(settings).plan(GARLIC, date(2020, 1, 1), date(2021, 6, 30))
    assert len(r) == 2
    assert r[0].params["p_productclscode"] == "01"
    assert w[0].params["p_productclscode"] == "02"
    assert r[0].params["p_itemcode"] == "258"

    session = FakeSession([
        FakeResponse({"data": {"error_code": "000", "item": [{"yyyy": "2020", "price": "5,000"}]}}),
        FakeResponse({"data": ["001"]}),  # 데이터 없음
    ])
    result = KamisRetailCollector(settings, session).collect(GARLIC, date(2020, 1, 1), date(2021, 6, 30))
    assert result.records == [
        {"_source": "kamis_retail", "_item": "garlic", "yyyy": "2020", "price": "5,000"}
    ]


def test_at_auction_one_request_per_day_and_paging(settings):
    c = AtAuctionCollector(settings)
    reqs = c.plan(ONION, date(2025, 1, 30), date(2025, 2, 2))
    assert [r.params["cond[trd_clcln_ymd::EQ]"] for r in reqs] == [
        "2025-01-30", "2025-01-31", "2025-02-01", "2025-02-02",
    ]

    c.rows_per_page = 2
    session = FakeSession([
        FakeResponse(dgk_page([{"n": 1}, {"n": 2}], 3)),
        FakeResponse(dgk_page([{"n": 3}], 3)),
    ])
    c.session = session
    result = c.collect(ONION, date(2025, 1, 30), date(2025, 1, 30))
    assert [r["n"] for r in result.records] == [1, 2, 3]
    assert [p["pageNo"] for _, p in session.calls] == [1, 2]
    assert session.calls[0][1]["serviceKey"] == "DGK"


def test_asos_one_request_per_station_and_year(settings):
    reqs = AsosCollector(settings).plan(ONION, date(2023, 3, 1), date(2024, 6, 30))
    assert len(reqs) == len(ONION.asos_stations) * 2
    assert reqs[0].params["startDt"] == "20230301"
    assert reqs[1].params["endDt"] == "20240630"


def test_pending_sources_raise_not_ready(settings):
    for name in ("settlement", "auction_standard", "garak"):
        with pytest.raises(NotReadyError):
            COLLECTORS[name](settings).plan(ONION, date(2024, 1, 1), date(2024, 1, 2))


def test_gateway_error_is_not_retried(settings):
    from farmprice.httpclient import ClientError, Request, fetch_json

    err = {"OpenAPI_ServiceResponse": {"cmmMsgHeader": {
        "errMsg": "SERVICE_KEY_IS_NOT_REGISTERED_ERROR",
        "returnAuthMsg": "등록되지 않은 서비스키", "returnReasonCode": "30"}}}
    session = FakeSession([FakeResponse(err, status=401)])
    with pytest.raises(ClientError, match="SERVICE_KEY_IS_NOT_REGISTERED_ERROR"):
        fetch_json(Request("https://x", {"serviceKey": "s"}), session)
    assert len(session.calls) == 1


def test_at_auction_result_code_zero_is_ok():
    payload = {"response": {"header": {"resultCode": "0", "resultMsg": "정상"},
                            "body": {"items": {"item": [{"scsbd_prc": "26000.000"}]}, "totalCount": 1}}}
    assert data_go_kr_items(payload) == ([{"scsbd_prc": "26000.000"}], 1)


def test_at_auction_filters_by_item_category(settings):
    req = AtAuctionCollector(settings).plan(GARLIC, date(2026, 12, 18), date(2026, 12, 18))[0]
    assert req.params["cond[gds_lclsf_cd::EQ]"] == "12"
    assert req.params["cond[gds_mclsf_cd::EQ]"] == "09"
    assert req.url.endswith("/katRealTime2/trades2")


def test_mafra_key_in_path_is_masked_and_paged(settings):
    from dataclasses import replace

    from farmprice.collectors.mafra import MafraAuctionCollector

    s = replace(settings, mafra_key="MK")
    c = MafraAuctionCollector(s)
    req = c.plan(ONION, date(2024, 5, 2), date(2024, 5, 2))[0]
    assert "MK" not in req.display()
    assert req.resolved_url().endswith("/openapi/MK/json/Grid_20240625000000000654_1/1/1000")
    assert req.params == {"SALEDATE": "20240502", "WHSALCD": "110001", "LARGE": "12", "MID": "01"}

    grid = "Grid_20240625000000000654_1"
    session = FakeSession([
        FakeResponse({grid: {"totalCnt": 1001, "result": {"code": "INFO-000"}, "row": [{"COST": 1}] * 1000}}),
        FakeResponse({grid: {"totalCnt": 1001, "result": {"code": "INFO-000"}, "row": [{"COST": 2}]}}),
    ])
    c.session = session
    result = c.collect(ONION, date(2024, 5, 2), date(2024, 5, 2))
    assert len(result.records) == 1001
    assert session.calls[1][0].endswith("/1001/2000")


def test_mafra_key_error_is_not_silent():
    from farmprice.collectors.mafra import parse_mafra

    with pytest.raises(RuntimeError, match="INFO-100"):
        parse_mafra({"result": {"code": "INFO-100", "message": "인증키가 유효하지 않습니다."}})
    assert parse_mafra({"Grid_x": {"result": {"code": "INFO-200"}}}) == ([], 0)


def test_mafra_filters_onion_and_garlic(settings):
    from dataclasses import replace

    from farmprice.collectors.mafra import MafraAuctionCollector

    c = MafraAuctionCollector(replace(settings, mafra_key="MK"))
    assert c.plan(ONION, date(2024, 12, 2), date(2024, 12, 2))[0].params["MID"] == "01"
    assert c.plan(GARLIC, date(2024, 12, 2), date(2024, 12, 2))[0].params["LARGE"] == "12"


def test_mafra_settlement_uses_its_grid(settings):
    from dataclasses import replace

    from farmprice.collectors.mafra import MafraSettlementCollector

    req = MafraSettlementCollector(replace(settings, mafra_key="MK")).plan(
        ONION, date(2020, 1, 6), date(2020, 1, 6))[0]
    assert "/Grid_20240625000000000653_1/1/1000" in req.resolved_url()


def test_retail_price_uses_kamis_codes_and_year_chunks(settings):
    from farmprice.collectors.retail_price import RetailPriceCollector

    reqs = RetailPriceCollector(settings).plan(ONION, date(2023, 6, 1), date(2024, 2, 1))
    assert len(reqs) == 2
    assert reqs[0].url.endswith("/B552845/periodRetail/price")
    assert reqs[0].params["cond[exmn_ymd::GTE]"] == "20230601"
    assert reqs[1].params["cond[exmn_ymd::LTE]"] == "20240201"
    assert reqs[0].params["cond[item_cd::EQ]"] == "245"
    assert reqs[0].params["cond[ctgry_cd::EQ]"] == "200"


def test_month_chunks_one_year_max():
    from farmprice.collectors.base import month_chunks

    assert month_chunks(date(2023, 11, 5), date(2025, 2, 1)) == [
        ("202311", "202410"), ("202411", "202502"),
    ]


CUSTOMS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<response><header><resultCode>00</resultCode><resultMsg>NORMAL SERVICE.</resultMsg></header>
<body><items>
<item><year>총계</year><statCd>-</statCd><hsCd>-</hsCd><impWgt>2000</impWgt><impDlr>5100</impDlr></item>
<item><year>2024.01</year><statCd>CN</statCd><hsCd>0703201000</hsCd><impWgt>1200</impWgt><impDlr>3000</impDlr></item>
<item><year>2024.02</year><statCd>CN</statCd><hsCd>0703201000</hsCd><impWgt>800</impWgt><impDlr>2100</impDlr></item>
</items><totalCount>2</totalCount></body></response>"""


class TextResponse:
    status_code = 200

    def __init__(self, text):
        self.text = text

    def json(self):
        raise ValueError("not json")


def test_customs_trade_parses_xml_and_supports_livestock(settings):
    from farmprice.collectors.customs_trade import CustomsTradeCollector

    c = CustomsTradeCollector(settings)
    beef = ITEMS["beef"]
    reqs = c.plan(beef, date(2020, 1, 1), date(2021, 12, 31))
    assert [(r.params["hsSgn"], r.params["strtYymm"]) for r in reqs] == [
        ("0201", "202001"), ("0201", "202101"), ("0202", "202001"), ("0202", "202101"),
    ]
    assert "cntyCd" not in reqs[0].params

    empty = "<response><header><resultCode>00</resultCode></header><body><items/></body></response>"
    c.session = FakeSession([TextResponse(CUSTOMS_XML)] + [TextResponse(empty)] * (len(GARLIC.hs_codes) - 1))
    result = c.collect(GARLIC, date(2024, 1, 1), date(2024, 2, 28))
    assert [r["impWgt"] for r in result.records] == ["1200", "800"]
    assert result.records[0]["_item"] == "garlic"


def test_customs_gateway_error_in_xml_is_raised(settings):
    from farmprice.collectors.customs_trade import CustomsTradeCollector
    from farmprice.httpclient import ClientError

    err = ("<OpenAPI_ServiceResponse><cmmMsgHeader><errMsg>SERVICE_KEY_IS_NOT_REGISTERED_ERROR</errMsg>"
           "<returnAuthMsg>등록되지 않은 서비스키</returnAuthMsg></cmmMsgHeader></OpenAPI_ServiceResponse>")
    c = CustomsTradeCollector(settings, FakeSession([TextResponse(err)]))
    with pytest.raises(ClientError, match="SERVICE_KEY_IS_NOT_REGISTERED"):
        c.collect(ONION, date(2024, 1, 1), date(2024, 1, 31))


def test_crop_only_collectors_reject_livestock(settings):
    with pytest.raises(NotReadyError):
        AtAuctionCollector(settings).plan(ITEMS["pork"], date(2024, 1, 1), date(2024, 1, 1))


def test_retail_price_livestock_uses_retail_codes(settings):
    from farmprice.collectors.retail_price import RetailPriceCollector

    reqs = RetailPriceCollector(settings).plan(ITEMS["beef"], date(2024, 1, 1), date(2024, 12, 31))
    assert [(r.params["cond[ctgry_cd::EQ]"], r.params["cond[item_cd::EQ]"]) for r in reqs] == [
        ("500", "4301"), ("500", "4401"),
    ]


def test_kosis_tables_split_old_and_new_livestock_tables(settings):
    reqs = KosisCollector(settings).plan(ITEMS["pork"], date(2010, 1, 1), date(2026, 12, 31))
    assert [(r.params["tblId"], r.params["startPrdDe"], r.params["endPrdDe"]) for r in reqs] == [
        ("DT_1EO099", "201001", "201704"), ("DT_1EO311", "201701", "202604"),
    ]
    assert reqs[1].params["objL2"] == "00"
    onion = KosisCollector(settings).plan(ONION, date(2000, 1, 1), date(2025, 12, 31))[0]
    assert onion.params["itmId"] == "T76 T78 T80 "
    assert onion.params["prdSe"] == "Y"


def test_ekape_monthly_and_daily_requests(settings):
    from farmprice.collectors.ekape import (
        EkapeAuctionCollector,
        EkapeConsumerPriceCollector,
        EkapeStockCollector,
    )

    beef, pork = ITEMS["beef"], ITEMS["pork"]
    reqs = EkapeConsumerPriceCollector(settings).plan(beef, date(2024, 11, 15), date(2025, 1, 2))
    assert [r.params["standYm"] for r in reqs] == ["202411", "202412", "202501"]
    assert reqs[0].params["judgeKind"] == "4301"
    stock = EkapeStockCollector(settings).plan(pork, date(2024, 12, 1), date(2024, 12, 31))[0]
    assert (stock.params["standYyyy"], stock.params["standMm"], stock.params["judgeKind"]) == ("2024", "12", "4304")
    auct = EkapeAuctionCollector(settings).plan(pork, date(2024, 12, 1), date(2024, 12, 2))
    assert [r.params["startYmd"] for r in auct] == ["20241201", "20241202"]
    assert auct[0].url.endswith("/auct/pigGrade")
    with pytest.raises(NotReadyError):
        EkapeStockCollector(settings).plan(ONION, date(2024, 1, 1), date(2024, 1, 1))

    xml = ("<response><header><resultCode>00</resultCode></header><body><items>"
           "<item><itemNm>안심</itemNm><ntslPrc>14104</ntslPrc></item></items></body></response>")
    c = EkapeConsumerPriceCollector(settings, FakeSession([TextResponse(xml)]))
    rec = c.collect(beef, date(2024, 10, 1), date(2024, 10, 31)).records[0]
    assert rec["standYm"] == "202410" and rec["ntslPrc"] == "14104"


def test_livestock_farms_chunks_and_filters(settings):
    from farmprice.collectors.livestock_farms import LivestockFarmsCollector

    reqs = LivestockFarmsCollector(settings).plan(ITEMS["beef"], date(1900, 1, 1), date(2001, 6, 30))
    got = [(r.params["cond[PRMN_LSFBIZ_SPECS::LIKE]"], r.params["cond[LCPMT_YMD::GTE]"],
            r.params["cond[LCPMT_YMD::LT]"]) for r in reqs]
    assert got == [
        ("한우", "19000101", "20000101"), ("한우", "20000101", "20010101"), ("한우", "20010101", "20010701"),
        ("육우", "19000101", "20000101"), ("육우", "20000101", "20010101"), ("육우", "20010101", "20010701"),
    ]


def test_monthly_price_uses_year_month_range(settings):
    from farmprice.collectors.monthly_price import MonthlyPriceCollector

    reqs = MonthlyPriceCollector(settings).plan(ONION, date(2023, 3, 1), date(2024, 2, 1))
    assert reqs[0].url.endswith("/B552845/perYearMonth/price")
    assert reqs[0].params["cond[exmn_ym::GTE]"] == "202303"
    assert reqs[1].params["cond[exmn_ym::LTE]"] == "202402"
    assert reqs[0].params["cond[item_cd::EQ]"] == "245"


def test_agri_weather_one_request_per_area_and_month(settings):
    from farmprice.collectors.agri_weather import AgriWeatherCollector, month_iter

    assert list(month_iter(date(2024, 11, 5), date(2025, 1, 1))) == [(2024, 11), (2024, 12), (2025, 1)]
    reqs = AgriWeatherCollector(settings).plan(GARLIC, date(2024, 11, 1), date(2025, 1, 31))
    assert len(reqs) == 3 * len(GARLIC.agri_weather_areas)
    assert reqs[0].params["obsr_Spot_Nm"] == "의성"
    assert reqs[0].params["search_Month"] == "11"


def test_agri_weather_parses_xml_payload(settings):
    from farmprice.collectors.agri_weather import AgriWeatherCollector
    from farmprice.httpclient import xml_to_dict

    xml = ("<response><header><result_Code>200</result_Code><result_Msg>정상</result_Msg></header>"
           "<body><rcdcnt>1</rcdcnt><page_No>1</page_No><total_Count>1</total_Count><items>"
           "<item><stn_Name>무안군 현경면</stn_Name><date>2024-05-01</date><rn>0.5</rn></item>"
           "</items></body></response>")
    records, total = AgriWeatherCollector(settings).parse(xml_to_dict(xml))
    assert total == 1 and records[0]["stn_Name"] == "무안군 현경면"
    with pytest.raises(RuntimeError, match="204"):
        AgriWeatherCollector(settings).parse(xml_to_dict(
            "<response><header><result_Code>204</result_Code><result_Msg>필수 요청변수 미입력</result_Msg></header></response>"))


def test_nias_report_only_once_for_livestock(settings):
    from farmprice.collectors.nias_report import NiasReportCollector

    c = NiasReportCollector(settings)
    assert c.plan(ITEMS["pork"], date(2022, 1, 1), date(2022, 12, 31)) == []
    req = c.plan(ITEMS["beef"], date(2022, 1, 1), date(2022, 12, 31))[0]
    assert req.url.endswith("/getList_api1") and req.params["startDate"] == "20220101"


def test_ekape_month_requests_whole_months_with_conditions(settings):
    from farmprice.collectors.ekape import EkapeAuctionMonthCollector

    c = EkapeAuctionMonthCollector(settings)
    beef = c.build_requests(ITEMS["beef"], date(2024, 2, 1), date(2024, 3, 31))
    assert [(r.params["startYmd"], r.params["endYmd"]) for r in beef] == [
        ("20240201", "20240229"), ("20240301", "20240331")]
    assert beef[0].params["sexCd"] == "025003"
    assert c.build_requests(ITEMS["pork"], date(2024, 2, 1), date(2024, 2, 1))[0].params["skinYn"] == "Y"


def test_region_price_one_request_per_city_and_year(settings):
    from farmprice.collectors.region_price import RegionPriceCollector, WHOLESALE_CITIES

    reqs = RegionPriceCollector(settings).plan(GARLIC, date(2024, 6, 1), date(2025, 1, 31))
    assert len(reqs) == 2 * len(WHOLESALE_CITIES) * len(GARLIC.retail_codes or [1])
    p = reqs[0].params
    assert reqs[0].url.endswith("/B552845/perRegion/price")
    assert p["cond[exmn_ymd::GTE]"] == "20240601"
    assert p["cond[exmn_ymd::LTE]"] == "20241231"
    assert p["cond[sgg_cd::EQ]"] == "1101"
    assert p["cond[se_cd::EQ]"] == "02"
    assert p["cond[item_cd::EQ]"] == "258"
