"""소스 이름 → 수집기 클래스."""

from farmprice.collectors.asos import AsosCollector
from farmprice.collectors.at_auction import AtAuctionCollector
from farmprice.collectors.base import Collector, CollectResult, NotReadyError
from farmprice.collectors.kamis import KamisRetailCollector, KamisWholesaleCollector
from farmprice.collectors.kosis import KosisCollector
from farmprice.collectors.mafra import MafraAuctionCollector, MafraSettlementCollector
from farmprice.collectors.pending import (
    AuctionStandardCollector,
    GarakCollector,
    SettlementCollector,
)

COLLECTORS: dict[str, type[Collector]] = {
    c.source: c
    for c in (
        KamisRetailCollector,
        KamisWholesaleCollector,
        AtAuctionCollector,
        SettlementCollector,
        AuctionStandardCollector,
        GarakCollector,
        MafraAuctionCollector,
        MafraSettlementCollector,
        AsosCollector,
        KosisCollector,
    )
}

__all__ = ["COLLECTORS", "Collector", "CollectResult", "NotReadyError"]
