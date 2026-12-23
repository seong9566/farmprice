"""소스 이름 → 수집기 클래스."""

from farmprice.collectors.agri_weather import AgriWeatherCollector
from farmprice.collectors.asos import AsosCollector
from farmprice.collectors.at_auction import AtAuctionCollector
from farmprice.collectors.base import Collector, CollectResult, NotReadyError
from farmprice.collectors.customs_trade import CustomsTradeCollector
from farmprice.collectors.ekape import (
    EkapeAuctionCollector,
    EkapeAuctionMonthCollector,
    EkapeConsumerPriceCollector,
    EkapeStockCollector,
)
from farmprice.collectors.kamis import KamisRetailCollector, KamisWholesaleCollector
from farmprice.collectors.kosis import KosisCollector
from farmprice.collectors.monthly_price import MonthlyPriceCollector
from farmprice.collectors.nias_report import NiasReportCollector
from farmprice.collectors.region_price import RegionPriceCollector
from farmprice.collectors.retail_price import RetailPriceCollector
from farmprice.collectors.livestock_farms import LivestockFarmsCollector
from farmprice.collectors.mafra import MafraAuctionCollector, MafraSettlementCollector
from farmprice.collectors.pending import (
    AuctionStandardCollector,
    GarakCollector,
    SettlementCollector,
)

COLLECTORS: dict[str, type[Collector]] = {
    c.source: c
    for c in (
        RetailPriceCollector,
        MonthlyPriceCollector,
        RegionPriceCollector,
        KamisRetailCollector,
        KamisWholesaleCollector,
        AtAuctionCollector,
        SettlementCollector,
        AuctionStandardCollector,
        GarakCollector,
        MafraAuctionCollector,
        MafraSettlementCollector,
        AsosCollector,
        AgriWeatherCollector,
        KosisCollector,
        CustomsTradeCollector,
        EkapeConsumerPriceCollector,
        EkapeStockCollector,
        EkapeAuctionCollector,
        EkapeAuctionMonthCollector,
        LivestockFarmsCollector,
        NiasReportCollector,
    )
}

__all__ = ["COLLECTORS", "Collector", "CollectResult", "NotReadyError"]
