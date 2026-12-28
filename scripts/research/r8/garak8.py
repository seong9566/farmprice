"""8차 자료 준비: 서울시 농수산물 경매 파일(OA-2662)에서 대상 품목의 품종별 일별 경락가 표를 만든다.

    python scripts/research/r8/garak8.py --zips <zip 폴더> --out <결과 폴더>

원자료 한 줄은 경매 한 건(상자당 가격)이고 칸은 품목명·단위·등급·가격·산지·친환경구분·입력일 일곱 개뿐이다.
거래 물량, 시장, 법인 칸이 없다. 그래서 건수(n)는 물량이 아니고, 가락시장만 따로 떼어 낼 수도 없다.
파일은 세 시기로 나뉜다. A(~2021-12)는 같은 줄이 거의 한 번씩만 들어 있고, B(2022-01~2024-08)는 같은 줄이
여러 번 들어 있으며(건수가 약 두 배), C(2024-09~)는 품종명이 없고 줄 수가 약 1/6이다. 시기를 넘겨 건수를 잇지 않는다.

만드는 것: garak_daily.parquet, garak_origin_daily.parquet, garak_origin_monthly.csv,
garak_origin_sigungu_monthly.csv, garak_variety_season.csv, garak_variety_year.csv, garak_names.csv,
garak_files.csv, garak_coverage_monthly.csv, QUALITY.md
"""

from __future__ import annotations

import argparse
import collections
import re
import shutil
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- 1. 품목 분류표
# 원자료의 [분류] → 이 표에서 쓰는 분류 묶음. 2024-09부터는 [분류] 없이 분류 이름만 온다.
CATS = {
    "양파": "양파", "양파(수입)": "양파", "마늘": "마늘", "사과": "사과", "배": "배",
    "배추": "배추", "얼갈이배추": "배추", "얼갈이": "배추", "알배기": "배추", "봄동배추": "배추", "봄동": "배추",
    "무": "무", "무우": "무", "열무": "무", "총각무": "무", "알타리무우": "무", "알타리무": "무",
    "양배추": "양배추", "당근": "당근", "상추": "상추", "시금치": "시금치",
    "파": "파", "대파": "파", "쪽파": "파", "실파": "파",
    "오이": "오이", "호박": "호박", "토마토": "토마토", "방울토마토": "토마토",
    "고추": "고추", "생고추": "고추", "풋고추": "고추", "꽈리고추": "고추", "홍고추": "고추", "붉은고추": "고추",
    "피망": "피망", "피망(단고추)": "피망", "파프리카": "피망",
    "가지": "가지", "딸기": "딸기", "수박": "수박", "=수박": "수박", "참외": "참외",
    "감귤": "감귤", "귤": "감귤", "만감": "감귤", "포도": "포도", "포도(수입)": "포도",
    "복숭아": "복숭아", "천도복숭아": "복숭아",
    "감": "감", "단감": "감", "떫은감": "감", "덟은감": "감",
    "감자": "감자", "고구마": "고구마", "고구마(국산)": "고구마",
    "쌀": "쌀", "미곡": "쌀", "찹쌀": "쌀", "현미": "쌀",
}
# C 시기(품종명 없음)에 분류 이름만으로는 대상 품목을 정할 수 없는 묶음. 옛 분류가 여러 품목을 품고 있었다.
C_ITEM = {"파": "파(미구분)", "호박": "호박(미구분)", "토마토": "토마토(미구분)", "고추": "고추(미구분)",
          "피망": "피망·파프리카(미구분)", "감": "감(미구분)"}
UNKNOWN = "미구분"
C_START = "2024-08-24"  # 이 날부터 품목명에 품종이 없다(8월 24~31일은 가지만 하루 70~90줄, 9월 2일부터 전 품목)
WORDS = {"양파": ["양파"], "마늘": ["마늘"], "사과": ["사과"], "배": ["배"], "배추": ["배추"], "무": ["무우", "무"],
         "양배추": ["양배추"], "당근": ["당근"], "상추": ["상추"], "시금치": ["시금치"], "파": ["파"], "오이": ["오이"],
         "호박": ["호박"], "토마토": ["방울토마토", "토마토"], "고추": ["고추", "생고추", "풋고추"],
         "피망": ["피망", "파프리카"], "가지": ["가지"], "딸기": ["딸기"], "수박": ["수박"], "참외": ["참외"],
         "감귤": ["감귤", "만감", "귤"], "포도": ["포도"], "복숭아": ["복숭아", "천도복숭아"], "감": ["단감", "감"],
         "감자": ["감자"], "고구마": ["고구마"], "쌀": ["쌀"]}
IMPORT = re.compile(r"수입|\(수\)")
ABROAD = re.compile(r"수입|중국|일본|미국|뉴질랜드|네덜란드|칠레|베트남|호주|페루|필리핀|태국|스페인|이집트|인도|멕시코|"
                    r"캐나다|러시아|남아프리카|이탈리아|터키|튀르키예|프랑스|브라질|우즈베키스탄|대만|벨기에|독일|이스라엘")


def strip_item(s: str, words: list[str]) -> str:
    """'신고(배)', '배(신고)', '(햇감자)감자', '딸기설향'처럼 품목 이름이 붙은 표기에서 품종 부분만 남긴다."""
    s = re.sub(r"\s+", "", s)
    for _ in range(3):
        before = s
        m = re.fullmatch(r"\(([^()]+)\)(.+)", s)
        if m:
            s = f"{m.group(2)}({m.group(1)})"
        m = re.fullmatch(r"([^()]+)\((.+?)\)?", s)
        if m:
            a, b = m.groups()
            if b in words:
                s = a
            elif a in words:
                s = b
        else:
            for w in words:
                if s != w and s.startswith(w):
                    s = s[len(w):]
                    break
                if s != w and s.endswith(w):
                    s = s[: -len(w)]
                    break
        if s == before:
            break
    return s


def first(rules: list[tuple[str, str]], s: str, default: str) -> str:
    for pattern, value in rules:
        if re.search(pattern, s):
            return value
    return default


APPLE = [("후브락스|후부락스", "후브락스"), ("로얄", "로얄후지"), ("미시마", "미시마"), ("미얀마|미안마|미야마", "미얀마"),
         ("미야비", "미야비"), ("히로사[끼키]", "히로사끼"), ("요까|료까|요카", "요까"), ("피덱스", "피덱스"),
         ("기꾸|기쿠", "기꾸8"), ("후지|부사", "후지"), ("홍로|홍노", "홍로"), ("아오리|쓰가루", "아오리(쓰가루)"),
         ("썸머킹", "썸머킹"), ("시나노스위트", "시나노스위트"), ("시나노골드", "시나노골드"), ("시나노레드", "시나노레드"),
         ("양광|양강", "양광"), ("감홍", "감홍"), ("아리수", "아리수"), ("홍옥", "홍옥"), ("애기|미니", "미니사과"),
         ("아이까향", "아이카향"), ("아이까|아이카", "아이카"), ("참피온|챔피언|챔피온", "챔피언"), ("[조죠]나골드", "조나골드")]
APPLE_GROUP = {v: "후지계" for v in ("후지", "로얄후지", "미시마", "미얀마", "미야비", "후브락스", "피덱스", "기꾸8")}
APPLE_GROUP.update({"히로사끼": "조숙후지계", "요까": "조숙후지계"})
GRAPE = [("블루베리", "블루베리"), ("샤인", "샤인머스캣"), ("캠벨|켐벨", "캠벨얼리"), ("거봉", "거봉"),
         (r"M\.?B\.?A|엠비에이|머루|마스캇베리|마스컷베리", "MBA(머루포도)"), ("데라웨어|델라웨어", "델라웨어"),
         ("세레단|새레단|세르단", "세레단"), ("네오마스캇|네오머스켓", "네오마스캇"), ("청포도|^포도\\(청\\)$", "청포도(품종 미구분)"),
         ("레드글로브", "레드글로브"), ("크림슨", "크림슨"), ("적포도", "적포도(품종 미구분)"), ("블랙올림피아", "블랙올림피아")]
PEACH = [("엘버트|엘바트|장호원", "엘버트(장호원황도)"), ("레드골드|래드골드", "레드골드"), ("천중도", "천중도백도"),
         ("유명", "유명백도"), ("그린황도", "그린황도"), ("단황도", "단황도"), ("플레이버탑|프레버탑", "플레이버탑"),
         ("환타지아|환타지", "환타지아"), ("선프레", "선프레"), ("그레이트", "그레이트")]
NECTARINE = re.compile("천도|천홍|선프레|환타지아|레드골드|신비|플레이버탑|후레부탄|하홍|옐로드림|스위트퀸|이노센스|수홍|오월도|후리다|신미|보배")
SWEET_PERSIMMON = [("부유", "부유"), ("송본", "송본"), ("상서", "상서"), ("태추", "태추"), ("서촌", "서촌"), ("조추", "조추"),
                   ("이두", "이두"), ("차랑|차량", "차랑"), ("대안", "대안"), ("감풍", "감풍"), ("원미", "원미"),
                   ("원추", "원추"), ("로망", "로망"), ("대홍", "대홍"), ("오벤", "오벤")]
ASTRINGENT = [("대봉|하지야", "대봉(하지야)"), ("약시", "약시"), ("반시", "반시"), ("연시|홍시", "연시·홍시"), ("둥시", "둥시"),
              ("월하시", "월하시"), ("도근", "도근"), ("고종시", "고종시")]
MANDARIN_LATE = [("한라봉|부지화", "한라봉"), ("천혜향", "천혜향"), ("레드향", "레드향"), ("황금향", "황금향"),
                 ("카라향", "카라향"), ("진지향", "진지향"), ("청견", "청견"), ("한라향", "한라향"), ("하귤", "하귤"),
                 ("천지향", "천지향"), ("소원홍", "소원홍"), ("홍미향", "홍미향")]
POTATO = [("수미|슈페리어", "수미"), ("두백", "두백"), ("대지", "대지"), ("조풍|시마바라", "조풍"), ("추백", "추백"),
          ("홍", "홍감자"), ("자주|자색|자심", "자주감자"), ("단오", "단오"), ("대서", "대서"), ("탐나", "탐나"),
          ("선농", "선농"), ("금황", "금황"), ("남작", "남작"), ("기타", "기타")]
SWEETPOTATO = [("단호밤", "단호밤"), ("호박밤|호밤", "호박밤"), ("호박", "호박"), ("밤", "밤"), ("풍원미", "풍원미"),
               ("호풍미", "호풍미"), ("소담미", "소담미"), ("베니", "베니지민"), ("황금", "황금"), ("자색|자주", "자색"),
               ("꿀", "꿀"), ("물|재래", "물(재래)"), ("호감미", "호감미"), ("기타", "기타")]
LETTUCE = [("로메인", "로메인"), ("꽃상추", "꽃상추"), ("쫑", "쫑상추"), ("청포기찹", "청포기찹"), ("적포기찹", "적포기찹"),
           ("포기찹", "포기찹"), ("흙적|묵적|흑적", "흑적"), (r"적포기|포기상추\(적\)", "적포기"), ("청포기", "청포기"),
           ("적축면", "적축면"), ("적치마", "적치마"), ("청축면", "청축면"), ("청치마", "청치마"), ("청", "청상추"),
           ("적", "적상추"), ("포기", "포기상추"), ("수경", "수경"), ("롤라", "롤라로사"), ("상추순", "상추순"), ("기타", "기타")]


def classify(cat: str, raw: str) -> tuple[str, str, str, str, bool]:
    """(분류, 품종 원문) → (item, kind, variety_std, variety_group, imported). 서로 다른 개념은 item이나 kind로 갈라 둔다."""
    base = CATS[cat]
    s = re.sub(r"\s+", "", raw)
    words = WORDS[base]
    g = strip_item(raw, words)
    imported = bool(IMPORT.search(s) or IMPORT.search(cat))
    item, kind, std, group = base, "일반", g, None
    if base == "양파":
        kind = first([("깐", "깐양파"), ("자주|적양파|적색", "자주양파")], s, "일반")
        std = first([("저장", "저장"), ("조생", "조생"), ("중생", "중생"), ("만생", "만생"), ("기타", "기타")], s, UNKNOWN)
    elif base == "마늘":
        kind = first([("쫑", "마늘쫑"), ("풋마늘|잎마늘", "풋마늘"), ("다진", "다진마늘"), ("깐", "깐마늘")], s, "통마늘")
        eco = first([("대서", "대서"), ("남도", "남도"), ("한지", "한지"), ("난지", "난지"), ("육쪽", "육쪽")], s, "")
        if kind == "통마늘":
            stage = first([("햇", "햇"), ("저장", "저장"), ("반접", "포장반접"), ("쪽마늘", "쪽마늘"), ("기타", "기타")], s, "")
            std = "-".join(x for x in (stage, eco) if x) or UNKNOWN
        else:
            std = eco or UNKNOWN
    elif base == "사과":
        std = first(APPLE, s, UNKNOWN if g in ("사과", "") else g)
        group = APPLE_GROUP.get(std)
    elif base == "배":
        std = first([("행수|향수", "행수"), ("만삼길", "만삼길"), ("만수", "만수")], s, UNKNOWN if g in ("배", "") else g)
    elif base == "배추":
        rules = [("절임", "절임배추"), ("우거지|뿌리|냉동", "우거지·가공"), ("알배기|쌈배추", "알배기·쌈배추"),
                 ("얼갈이|얼가리|솎음", "얼갈이"), ("봄동", "봄동")]
        kind = first(rules, s, "") or first(rules, cat, "통배추")
        if kind == "통배추":
            std = first([("가을|김장", "가을(김장)"), ("고냉지|고랭지", "고랭지"), ("봄", "봄"), ("여름", "여름"),
                         ("월동", "월동"), ("저장", "저장"), ("망배추", "망배추"), ("포장", "포장배추"), ("다듬", "다듬"),
                         ("(?i)box", "박스"), ("기타", "기타")], s, UNKNOWN)
        else:
            std = first([("쌈배추", "쌈배추"), ("알배기", "알배기"), ("솎음", "솎음"), ("단", "단"), ("기타", "기타")], s, kind)
    elif base == "무":
        kind = first([("열무", "열무"), ("총각|알타리|초롱", "총각무"), ("적환", "적환무"), ("말랭이|무청|단무지", "가공"),
                      ("순무|자색|적색|홍무", "기타무")], s + cat, "무")
        if kind == "무":
            std = first([("월동", "월동"), ("고냉지|고랭지", "고랭지"), ("동치미", "동치미"), ("가을|김장", "가을(김장)"),
                         ("여름", "여름"), ("봄", "봄"), ("저장", "저장"), ("세척", "세척"), ("다발", "다발"), ("마대", "마대"),
                         ("천수", "천수"), ("기타", "기타")], s, UNKNOWN)
        else:
            std = first([("솎음", "솎음"), ("단", "단"), ("초롱", "초롱무"), ("기타", "기타")], s, kind)
    elif base == "양배추":
        kind = first([("적채|빨간|적양배추", "적채"), ("방울", "방울양배추"), ("꼬꼬마|꼬깔", "꼬꼬마·꼬깔")], s, "양배추")
        std = first([("저장", "저장"), ("제주", "제주산"), ("기타", "기타")], s, UNKNOWN) if kind == "양배추" else kind
    elif base == "당근":
        std = first([("세척", "세척"), ("흙", "흙당근"), ("꼬마", "꼬마당근"), ("기타", "기타")], s, UNKNOWN)
    elif base == "상추":
        std = first(LETTUCE, s, UNKNOWN)
    elif base == "시금치":
        std = first([("섬초", "섬초"), ("포항초", "포항초"), ("보물초", "보물초(남해)"), ("영해초", "영해초"),
                     ("겨울", "겨울시금치"), ("단", "단"), ("기타", "기타")], s, UNKNOWN)
    elif base == "파":
        name = s + cat
        if "쪽파" in name or "깐파" in name:
            item = "쪽파"
            kind = first([("깐", "깐쪽파"), ("포장", "포장쪽파"), ("산물", "산물쪽파")], s, "일반")
            std = first([("(?i)box", "박스"), ("단", "단"), ("바라", "바라"), ("기타", "기타")], s, UNKNOWN)
        elif "실파" in name:
            item, std = "실파", first([("깐", "깐실파")], s, UNKNOWN)
        elif "대파" in name:
            item = "대파"
            kind = first([("깐", "깐대파"), ("포장", "포장대파")], s, "일반")
            std = first([("(?i)box", "박스"), ("단", "단"), ("기타", "기타")], s, UNKNOWN)
        else:
            item, std = "파(기타)", g
    elif base == "오이":
        kind = first([("노각", "노각"), ("여주", "여주")], s, "일반")
        std = first([("다다기", "백다다기"), ("취청|청오이", "취청"), ("청풍", "청풍"), ("가시", "가시"), ("미니", "미니오이"),
                     ("B/P", "B/P"), ("노각", "노각"), ("기타", "기타")], s, UNKNOWN if g in ("오이", "") else g)
    elif base == "호박":
        if re.search("인큐|애호박", s):
            item, kind, std = "애호박", ("인큐애호박" if "인큐" in s else "일반"), UNKNOWN
        else:
            item = "호박(기타)"
            kind = first([("쥬키니|추키니|돼지호박", "쥬키니"), ("단호박", "단호박"), ("풋|둥근", "풋호박(둥근)"),
                          ("늙은", "늙은호박"), ("다보", "다보다"), ("고지|건호박", "가공")], s, "기타")
            std = first([("미니", "미니단호박")], s, kind)
    elif base == "토마토":
        small = re.search("대추|방울|요요", s) or (cat == "방울토마토" and "송이" not in s)
        if small:
            item = "방울토마토"
            kind = "대추방울" if "대추" in s else "방울"
            std = first([("호피", "대추호피"), ("혼합", "대추혼합"), ("흑|블랙", "흑" + kind), ("빨강", "대추빨강"),
                         ("노랑", "대추노랑"), ("주황", "대추주황"), ("요요", "요요"), ("기타", "기타")], s, UNKNOWN)
        else:
            item = "토마토"
            kind = first([("대저", "대저"), ("흑|쿠마토|블랙", "흑토마토"), ("송이", "송이토마토")], s, "일반")
            std = first([("완숙", "완숙"), ("찰", "찰토마토"), ("적색", "적색"), ("도색", "도색"), ("스낵", "스낵"),
                         ("애플", "애플"), ("기타", "기타")], s, UNKNOWN) if kind == "일반" else kind
    elif base == "고추":
        if "건고추" in s:
            item, kind, std = "건고추", "건고추", "건고추"
        elif "홍청양" in s:
            item, kind, std = "홍고추", "홍청양", "홍청양"
        elif re.search("홍고추|홍초|붉은", s) or (cat in ("홍고추", "붉은고추")):
            item, kind, std = "홍고추", "홍고추", "홍고추"
        else:
            item = "풋고추"
            kind = first([("꽈리", "꽈리"), ("청양|청량", "청양"), ("오이맛|아삭이", "오이맛"),
                          ("녹광|롱그린|청초|풋고추|퍼펙트|퍼펙토|길상|청산|애초|애기", "풋고추"),
                          ("반홍|청홍", "반홍"), ("가지", "가지고추"), ("절임", "절임용")], s + ("꽈리" if cat == "꽈리고추" else ""),
                         "풋고추" if g in ("고추", "생고추", "풋고추", "일반", "") else "기타")
            std = first([("애청양|애기청량", "애청양"), ("청양|청량", "청양"), ("꽈리", "꽈리"), ("오이맛|아삭이", "오이맛"),
                         ("녹광", "녹광"), ("롱그린", "롱그린"), ("청초", "청초"), ("퍼펙트|퍼펙토", "퍼펙트"),
                         ("애초|애기", "애기고추"), ("기타", "기타")], s, UNKNOWN if kind == "풋고추" else g)
    elif base == "피망":
        if "파프리카" in s or (cat == "파프리카" and "피망" not in s):
            item = "파프리카"
            std = first([("홍|빨강", "빨강"), ("노랑", "노랑"), ("주황|오렌지", "주황"), ("청|녹색", "녹색"), ("보라", "보라"),
                         ("기타", "기타")], s, UNKNOWN)
        else:
            item = "피망"
            std = first([("반홍", "반홍"), ("홍", "홍피망"), ("청", "청피망"), ("노랑", "노랑피망")], s, UNKNOWN)
    elif base == "가지":
        kind = "건가지" if "건" in s else "일반"
        std = first([("기타", "기타")], s, UNKNOWN)
    elif base == "딸기":
        if re.search("산딸기|복분자|냉동", s):
            item, kind = "딸기(기타)", first([("산딸기", "산딸기"), ("복분자", "복분자")], s, "냉동")
            std = kind
        else:
            std = first([("산타|싼타", "산타"), ("킹스베리|킹베리", "킹스베리"), ("기타", "기타")], s,
                        UNKNOWN if g in ("딸기", "") else g)
    elif base == "수박":
        kind = first([("복수박", "복수박"), ("애플", "애플수박"), ("망고", "블랙망고수박"), ("미니", "미니수박"),
                      ("흑|블랙", "흑수박"), ("노란", "노란수박")], s, "일반")
        box = "박스" if re.search("(?i)box|박스|포장", s) else "통"
        std = box + ("-꼭지절단" if "꼭지" in s else "") + ("-꿀수박" if "꿀" in s else "")
    elif base == "참외":
        std = first([("금싸라기", "금싸라기"), ("개구리", "개구리참외"), ("은천", "은천"), ("노랑", "노랑참외"),
                     ("기타", "기타")], s, UNKNOWN)
    elif base == "감귤":
        late = first(MANDARIN_LATE, s, "")
        if re.search("금감|금귤", s):
            item, kind, std = "금감", "금감", "금감"
        elif late or (cat == "만감" and "감귤" not in s):
            kind, std = "만감류", late or g
        else:
            kind = "온주"
            how = first([("하우스", "하우스"), ("비가림", "비가림"), ("타이벡|타이백", "타이벡")], s, "")
            when = first([("극조생", "극조생"), ("유라조생", "유라조생"), ("조생", "조생"), ("성전", "성전"), ("고림", "고림"),
                          ("기타", "기타")], s, "")
            std = "-".join(x for x in (when, how) if x) or UNKNOWN
    elif base == "포도":
        std = first(GRAPE, s, UNKNOWN if g in ("포도", "", "수입", "포도(수입)") else g)
        if std == "블루베리":
            item = "포도(기타)"
    elif base == "복숭아":
        std = first(PEACH, s, UNKNOWN if g in ("복숭아", "") else g)
        kind = ("천도" if cat == "천도복숭아" or NECTARINE.search(s) else
                "황도" if "황도" in std else "백도" if "백도" in std else "털복숭아" if "털복숭아" in s else UNKNOWN)
    elif base == "감":
        if re.search("말랭이|곶감", s):
            item, kind, std = "감(가공)", first([("곶감", "곶감")], s, "감말랭이"), "가공"
        else:
            hard, sweet = first(ASTRINGENT, s, ""), first(SWEET_PERSIMMON, s, "")
            if hard or (cat in ("떫은감", "덟은감") and not sweet):
                item, std = "떫은감", hard or first([("기타", "기타")], s, UNKNOWN if g in ("감", "떫은감", "떫은", "") else g)
            elif sweet or "단감" in s or cat == "단감":
                item, std = "단감", sweet or first([("기타", "기타")], s, UNKNOWN)
            else:
                item, std = "감(미구분)", first([("기타", "기타")], s, UNKNOWN)
    elif base == "감자":
        if "돼지" in s:
            item, kind, std = "돼지감자", "돼지감자", "돼지감자"
        else:
            kind = first([("깐", "깐감자"), ("햇", "햇"), ("저장", "저장"), ("2모작", "2모작")], s, "일반")
            std = first(POTATO, s, UNKNOWN)
    elif base == "고구마":
        kind = "세척" if "세척" in s else "일반"
        std = first(SWEETPOTATO, s, UNKNOWN)
    if imported:
        std = re.sub(r"\(?수입\)?", "", std) or UNKNOWN
        kind = "수입" if kind == "일반" else f"수입-{kind}"
    return item, kind, std, group or std, imported


# ---------------------------------------------------------------- 2. 읽기
SPLIT = re.compile(r'"\s*[;,]\s*"')
KG = re.compile(r"\d*\.?\d+kg", re.IGNORECASE)
DAY = re.compile(r"\d{8}")
KEYS = ["date", "name", "unit", "grade", "origin", "eco", "price"]


def cells(line: str) -> tuple[list[str] | None, str]:
    """한 줄을 일곱 칸으로 나눈다. 따옴표가 있는 줄, 없는 줄, 이름의 쉼표 때문에 칸이 밀린 줄을 모두 받는다."""
    quoted = line.startswith('"')
    c = SPLIT.split(line.strip('"')) if quoted else line.split(",")
    if quoted and len(c) < 7:  # 2024-08: 쉼표가 든 품목명에만 따옴표가 붙어 있다
        c = [x.strip('"') for x in line.split(",")]
    if len(c) == 7 and KG.fullmatch(c[1]) and c[3].isdigit() and DAY.fullmatch(c[6]):
        return c, "plain"
    i = next((k for k in range(1, len(c)) if KG.fullmatch(c[k].strip())), None)
    if i is None or len(c) < i + 4:
        return None, "bad"
    price, _, more = c[i + 2].partition(",")  # "2000,강원 영월군"처럼 가격과 산지가 한 칸에 든 줄
    j = next((k for k in range(i + 3, len(c)) if DAY.fullmatch(c[k].strip())), None)
    if j is None or j < i + 4:
        return None, "bad"
    origin = ",".join(([more] if more else []) + c[i + 3:j - 1])
    kind = "plain8" if (len(c) == 8 and i == 1 and not more) else "repaired"
    return [",".join(c[:i]), c[i], c[i + 1], price, origin, c[j - 1], c[j]], kind


def read_member(job: tuple[str, str, str]) -> dict:
    path, member, tmp = job
    raw = zipfile.ZipFile(path).read(member)
    try:
        text, encoding = raw.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        try:
            text, encoding = raw.decode("cp949"), "cp949"
        except UnicodeDecodeError:
            text, encoding = raw.decode("cp949", "replace"), "cp949(깨진 글자 있음)"
    lines = text.splitlines()
    header, kinds, days = lines[0], collections.Counter(), collections.Counter()
    all_cats, rows = collections.Counter(), collections.Counter()
    quote, month_rows = collections.Counter(), collections.Counter()
    for line in lines[1:]:
        line = line.strip()
        if not line:
            continue
        quote['";"' if '";"' in line else '","' if '","' in line else "따옴표 없는 ,"] += 1
        c, how = cells(line)
        kinds[how] += 1
        if c is None:
            continue
        name = c[0].strip()
        m = re.match(r"^\[([^\]]*)\]", name)
        cat = m.group(1) if m else name
        month = c[6][:6]
        all_cats[(month, bool(m))] += 1
        month_rows[month] += 1
        days[c[6]] += 1
        if cat in CATS:
            rows[(c[6], name, c[1].strip().lower(), c[2].strip(), c[4].strip(), c[5].strip(), c[3].strip())] += 1
    d = pd.DataFrame([(*k, v) for k, v in rows.items()], columns=[*KEYS, "n"])
    d["price"] = pd.to_numeric(d.price, errors="coerce")
    for col in ("name", "unit", "grade", "origin", "eco"):
        d[col] = d[col].astype("category")
    d.to_parquet(Path(tmp) / f"{Path(path).stem}__{Path(member).stem}.parquet", index=False)
    ds = sorted(days)
    return {"zip": Path(path).name, "file": member, "bytes": len(raw), "encoding": encoding, "header": header,
            "header_cells": len(re.split(r"[;,]", header.rstrip(","))), "delimiter": dict(quote), "rows": sum(kinds.values()),
            "rows_plain": kinds["plain"], "rows_8cells": kinds["plain8"], "rows_repaired": kinds["repaired"],
            "rows_bad": kinds["bad"], "first_day": ds[0] if ds else None, "last_day": ds[-1] if ds else None,
            "days": len(ds), "target_rows": int(d.n.sum()), "bracket_rows": sum(v for (_, b), v in all_cats.items() if b),
            "month_rows": dict(month_rows), "day_rows": dict(days)}


# ---------------------------------------------------------------- 3. 정리
SIDO = [("서울", "서울"), ("부산", "부산"), ("대구", "대구"), ("인천", "인천"), ("광주", "광주"), ("대전", "대전"),
        ("울산", "울산"), ("세종", "세종"), ("경기", "경기"), ("강원", "강원"), ("충청북도|충북", "충북"),
        ("충청남도|충남", "충남"), ("전라북도|전북", "전북"), ("전라남도|전남", "전남"), ("경상북도|경북", "경북"),
        ("경상남도|경남", "경남"), ("제주", "제주")]


def place(origin: str) -> tuple[str, str]:
    """산지 원문 → (시도, 시군). 시도 표기는 '경북'과 '경상북도'가 섞여 있어 줄임말로 맞춘다."""
    o = re.sub(r"\s+", " ", origin).strip()
    if not o:
        return "미상", "미상"
    if ABROAD.search(o):
        return "수입", re.sub(r"^수입\s*", "", o) or "수입"
    if o in ("국내산", "국산"):
        return "국내산(시도 미상)", "국내산(시도 미상)"
    head, _, rest = o.partition(" ")
    for pattern, name in SIDO:
        if re.match(pattern, head):
            return name, f"{name} {rest.strip()}" if rest.strip() else f"{name} (시군 미상)"
    return "기타", o


def era(date: pd.Series) -> pd.Series:
    return pd.Series(np.select([date < "2022-01-01", date < C_START], ["A", "B"], "C"), index=date.index)


def weighted_stats(d: pd.DataFrame, keys: list[str], value: str) -> pd.DataFrame:
    """건수(n)를 무게로 한 가운데값·평균과, 같은 줄을 한 번만 센 가운데값·평균."""
    g = d.groupby(keys, observed=True, sort=False)
    out = g.agg(n=("n", "sum"), n_distinct=("n", "size"), **{f"{value}_median_distinct": (value, "median"),
                                                               f"{value}_mean_distinct": (value, "mean"),
                                                               f"{value}_min": (value, "min"), f"{value}_max": (value, "max")})
    wide = d.loc[d.index.repeat(d.n), [*keys, value]]
    out[f"{value}_median"] = wide.groupby(keys, observed=True, sort=False)[value].median()
    out[f"{value}_mean"] = (d[value] * d.n).groupby([d[k] for k in keys], observed=True, sort=False).sum() / out.n
    return out.reset_index()


def tidy(tmp: Path, year: int, names: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    parts = [pd.read_parquet(p) for p in sorted(tmp.glob("*.parquet"))]
    d = pd.concat([p[p.date.str[:4] == str(year)] for p in parts], ignore_index=True)
    del parts
    stats = {"year": year, "rows": int(d.n.sum())}
    if d.empty:
        return pd.DataFrame(), pd.DataFrame(), stats
    for col in ("name", "unit", "grade", "origin", "eco"):
        d[col] = d[col].astype(str)
    d["date"] = pd.to_datetime(d.date, format="%Y%m%d", errors="coerce")
    stats["bad_date"] = int(d.loc[d.date.isna(), "n"].sum())
    d = d[d.date.notna()]
    cat = d.name.str.extract(r"^\[([^\]]*)\]")[0]
    d["category"] = cat.fillna(d.name)
    d["variety"] = np.where(cat.notna(), d.name.str.replace(r"^\[[^\]]*\]", "", regex=True).str.strip(), "")
    d["era"] = era(d.date).to_numpy()
    for key in d[["category", "variety"]].drop_duplicates().itertuples(index=False):
        if key not in names:
            if key.variety == "" and key.category in CATS:  # 품종명이 없는 줄(C 시기)
                base = CATS[key.category]
                names[tuple(key)] = (C_ITEM.get(base, base), UNKNOWN, "", "", False)
            else:
                names[tuple(key)] = classify(key.category, key.variety)
    table = pd.DataFrame([(*k, *v) for k, v in names.items()],
                         columns=["category", "variety", "item", "kind", "variety_std", "variety_group", "imported"])
    d = d.merge(table, on=["category", "variety"], how="left")
    d["unit_kg"] = pd.to_numeric(d.unit.str.extract(r"^(\d*\.?\d+)kg$")[0], errors="coerce")
    abroad = d.origin.str.contains(ABROAD)
    d.loc[abroad & ~d.imported & ~d.kind.str.startswith("수입"), "kind"] = "수입-" + d.kind  # 이름엔 없지만 산지가 외국
    d.loc[abroad, "imported"] = True
    d["kind"] = d.kind.str.replace("수입-일반", "수입").str.replace(f"수입-{UNKNOWN}", f"수입({UNKNOWN})")
    # 이상값: 가격 0 이하, 단위 0kg, 1000kg 이상(차떼기·톤 단위로 보이며 상자 값과 섞을 수 없음)
    stats["price_le0"] = int(d.loc[~(d.price > 0), "n"].sum())
    d = d[d.price > 0]
    convertible = d.unit_kg.gt(0) & d.unit_kg.lt(1000)
    stats["unit_not_convertible"] = int(d.loc[~convertible, "n"].sum())
    d["price_kg"] = np.where(convertible, d.price / d.unit_kg, np.nan)
    d["month"] = d.date.dt.to_period("M").astype(str)
    ref_keys = ["item", "kind", "variety_std", "month"]
    ok = d[convertible]
    ref = ok.loc[ok.index.repeat(ok.n)].groupby(ref_keys, observed=True).price_kg.median().rename("ref").reset_index()
    d = d.merge(ref, on=ref_keys, how="left")
    wild = convertible.to_numpy() & ~d.price_kg.between(d.ref / 10, d.ref * 10).to_numpy()
    stats["outlier_10x"] = int(d.loc[wild, "n"].sum())
    stats["outlier_by_item"] = d[wild].groupby("item").n.sum().to_dict()
    stats["rows_by_item_era"] = d.groupby(["item", "era"]).n.sum().to_dict()
    d = d[~wild]
    keys = ["date", "era", "item", "kind", "variety", "variety_std", "variety_group", "category", "imported", "grade", "unit"]
    part = d[d.price_kg.notna()]
    daily = weighted_stats(part, keys, "price_kg")
    daily["unit_kg"] = pd.to_numeric(daily.unit.str.extract(r"^(\d*\.?\d+)kg$")[0], errors="coerce")
    daily["price_unit_median"] = daily.price_kg_median * daily.unit_kg
    rest = d[d.price_kg.isna()]
    if len(rest):
        other = weighted_stats(rest, keys, "price").rename(columns={"price_median": "price_unit_median", "price_mean": "price_unit_mean"})
        other["unit_kg"] = pd.to_numeric(other.unit.str.extract(r"^(\d*\.?\d+)kg$")[0], errors="coerce")
        daily = pd.concat([daily, other[[*keys, "n", "n_distinct", "unit_kg", "price_unit_median", "price_unit_mean"]]], ignore_index=True)
    places = {o: place(o) for o in d.origin.unique()}
    d["sido"] = d.origin.map(lambda o: places[o][0])
    d["sigungu"] = d.origin.map(lambda o: places[o][1])
    origin = d.groupby(["date", "era", "item", "kind", "sido", "sigungu"], observed=True).agg(n=("n", "sum"), n_distinct=("n", "size")).reset_index()
    eco = d.groupby(["item", "era", "eco"]).n.sum()
    stats["eco"] = eco.to_dict()
    return daily, origin, stats


# ---------------------------------------------------------------- 4. 표
DATA_GAPS = [("2017-12-19", "2018-06-21"), ("2020-01-03", "2020-02-12")]  # 원자료에 날짜 자체가 없는 구간(파일 조사로 확인)


def months_text(g: pd.DataFrame) -> str:
    by = g.groupby(g.date.dt.year).apply(lambda x: ",".join(str(m) for m in sorted(x.date.dt.month.unique())))
    return "; ".join(f"{y}:{m}" for y, m in by.items())


def season_tables(daily: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """품목×구분×품종(variety_std)의 거래 기간과 해마다의 출하 시작일. 국산만, 품종명이 있는 A·B 시기만 쓴다."""
    d = daily[(daily.era != "C") & ~daily.imported]
    day = d.groupby(["item", "kind", "variety_std", "date"], observed=True).agg(n=("n", "sum"), n_distinct=("n_distinct", "sum")).reset_index()
    gaps = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in DATA_GAPS]
    rows, years = [], []
    for (item, kind, variety), g in day.groupby(["item", "kind", "variety_std"], observed=True):
        g = g.sort_values("date")
        # 출하 시작: 45일 넘게 거래가 없다가 다시 나온 첫 날. 원자료 공백이 끝나고 10일 안에 나온 날은 시작일로 치지 않는다.
        prev = g.date.shift()
        start = g[(g.date - prev).dt.days > 45]
        real = [s for s, p in zip(start.date, prev[start.index])
                if not any(p <= b and a <= s <= b + pd.Timedelta(days=10) for a, b in gaps)]
        firm = []
        for s in real:  # 시작 뒤 30일 안에서 하루 5건 이상이 처음 나온 날
            w = g[(g.date >= s) & (g.date <= s + pd.Timedelta(days=30)) & (g.n_distinct >= 5)]
            firm.append(w.date.iloc[0].strftime("%Y-%m-%d") if len(w) else "")
        rows.append({"item": item, "kind": kind, "variety_std": variety, "first_day": g.date.iloc[0].date(),
                     "last_day": g.date.iloc[-1].date(), "trade_days": len(g), "n": int(g.n.sum()),
                     "n_distinct": int(g.n_distinct.sum()), "months_by_year": months_text(g),
                     "season_starts": "; ".join(s.strftime("%Y-%m-%d") for s in real),
                     "season_starts_5plus": "; ".join(firm),
                     "season_start_doy_median": float(np.median([s.dayofyear for s in real])) if real else np.nan,
                     "season_start_doy_min": min((s.dayofyear for s in real), default=np.nan),
                     "season_start_doy_max": max((s.dayofyear for s in real), default=np.nan)})
        for year, y in g.groupby(g.date.dt.year):
            busy = y[y.n_distinct >= 5]
            years.append({"item": item, "kind": kind, "variety_std": variety, "year": year,
                          "months": ",".join(str(m) for m in sorted(y.date.dt.month.unique())),
                          "first_day": y.date.iloc[0].date(), "last_day": y.date.iloc[-1].date(),
                          "first_day_5plus": busy.date.iloc[0].date() if len(busy) else None,
                          "season_start": "; ".join(s.strftime("%Y-%m-%d") for s in real if s.year == year),
                          "trade_days": len(y), "n": int(y.n.sum()), "n_distinct": int(y.n_distinct.sum())})
    spellings = d.groupby(["item", "kind", "variety_std"], observed=True).variety.agg(lambda x: " | ".join(sorted(set(x)))).rename("spellings")
    season = pd.DataFrame(rows).merge(spellings.reset_index(), on=["item", "kind", "variety_std"], how="left")
    return season.sort_values(["item", "n"], ascending=[True, False]), pd.DataFrame(years)


def origin_monthly(origin: pd.DataFrame, level: str) -> pd.DataFrame:
    o = origin.assign(month=origin.date.dt.to_period("M").astype(str))
    keys = ["item", "month", "era", level] if level == "sido" else ["item", "month", "era", "sido", level]
    m = o.groupby(keys, observed=True).agg(n=("n", "sum"), n_distinct=("n_distinct", "sum")).reset_index()
    total = m.groupby(["item", "month"]).n.transform("sum")
    m["share"] = (m.n / total).round(5)
    m["share_distinct"] = (m.n_distinct / m.groupby(["item", "month"]).n_distinct.transform("sum")).round(5)
    return m.sort_values(["item", "month", "n"], ascending=[True, True, False])


def md_table(d: pd.DataFrame) -> str:
    head = "| " + " | ".join(str(c) for c in d.columns) + " |\n|" + "---|" * len(d.columns) + "\n"
    return head + "\n".join("| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |" for row in d.itertuples(index=False)) + "\n"


def quality(out: Path, files: pd.DataFrame, daily: pd.DataFrame, stats: list[dict], season: pd.DataFrame, coverage: pd.DataFrame) -> None:
    total = int(files.rows.sum())
    d = daily.assign(month=daily.date.dt.to_period("M").astype(str))
    lines = ["# 서울시 농수산물 경매 파일(OA-2662) 품질 기록 — 8차 자료 준비", "",
             "이 글의 숫자는 모두 `scripts/research/r8/garak8.py`가 원자료 zip에서 센 값이다.", "",
             "## 1. 요약", "",
             f"- 파일 {len(files)}개(zip {files.zip.nunique()}개), 자료 줄 {total:,}개. 대상 분류에 드는 줄은 {int(files.target_rows.sum()):,}개.",
             f"- 날짜 범위 {files.first_day.min()}~{files.last_day.max()}, 거래일 {int(coverage.days.sum()):,}일.",
             "- 칸은 품목명·단위·등급·가격·산지·친환경구분·입력일 일곱 개다. **거래 물량, 시장, 법인 칸이 없다.** "
             "가락시장만 따로 고를 수 없고, 건수를 물량으로 쓸 수 없다.",
             "- 쌀은 파일에 없다(분류 이름에 쌀·미곡·찹쌀·현미 없음). 한우·돼지도 없다.",
             "- 단위는 모두 `숫자kg` 꼴이라 kg 값으로 바꿀 수 있다. 1000kg 이상과 0kg만 바꾸지 않았다.", ""]
    lines += ["## 2. 세 시기", "",
              "| 시기 | 기간 | 품종명 | 같은 줄의 중복 | 달마다 줄 수(전체 품목) |", "|---|---|---|---|---|"]
    cov = coverage.assign(era=era(pd.to_datetime(coverage.month + "-01")).to_numpy())
    for e, label, name, dup in (("A", "2017-11~2021-12", "있음", "거의 없음(같은 줄이 한 번만 남아 있음)"),
                                ("B", "2022-01~2024-08-23", "있음", "있음(경매 건마다 한 줄)"),
                                ("C", "2024-08-24~", "**없음**(분류 이름만)", "있음")):
        c = cov[(cov.era == e) & (cov.days >= 15)]
        lines.append(f"| {e} | {label} | {name} | {dup} | 가운데값 {int(c.rows.median()):,} (최소 {int(c.rows.min()):,}, 최대 {int(c.rows.max()):,}) |")
    ratio = d.groupby("era").agg(n=("n", "sum"), n_distinct=("n_distinct", "sum"))
    lines += ["", "대상 품목에서 줄 수 ÷ 서로 다른 줄 수(같은 날·품목명·단위·등급·산지·친환경·가격): "
              + ", ".join(f"{e} {r.n / r.n_distinct:.2f}" for e, r in ratio.iterrows()) + ".",
              "A 시기의 건수는 사실상 '서로 다른 값의 수'이므로 B·C의 `n`과 잇지 말고, 시기를 넘겨 비교할 때는 `n_distinct`와 "
              "`price_kg_median_distinct`를 쓴다.", ""]
    lines += ["## 3. 파일별 줄 수와 칸 구성", "", "원자료에 날짜가 없는 구간: 2017-12-19~2018-06-21, 2020-01(5일뿐), 2020-02-01~02-05 부근. "
              "2017년 파일은 2017-11-01~12-18뿐이다.", "",
              md_table(files[["zip", "file", "encoding", "delimiter", "header_cells", "rows", "rows_8cells", "rows_repaired",
                              "rows_bad", "first_day", "last_day", "days", "target_rows"]])]
    lines += ["칸 구성의 변화:", "",
              "- 구분자: 2017·2018·2019 상반기는 `\";\"`, 2019 하반기부터 `\",\"`. 2019 상반기 파일은 머리줄만 쉼표다.",
              "- 2020-07·08은 여덟째 칸(입력 시각)이 붙어 있다. 일곱 칸만 읽었다.",
              "- 2024-08과 2024-12는 따옴표가 없다. 2024-12는 줄 끝에 쉼표가 하나 더 있다. 산지·품목명 안의 쉼표는 단위 칸(`숫자kg`)과 "
              "날짜 칸(여덟 자리)을 기준으로 다시 맞췄다(`rows_repaired`).",
              "- 2019 하반기 파일에는 품목명에 쉼표가 든 줄(예: `아오리(쓰가루,동북7호)`)이 한 칸씩 밀려 가격과 산지가 한 칸에 들어 있다. 같은 방법으로 고쳤다.",
              "- 2021년 달 파일은 앞 달 말일이 다음 달 파일에 일부 들어 있다(예: 2021-03-31). 두 파일의 줄이 겹치지 않아 그대로 합쳤다.",
              "- 인코딩은 모두 cp949였다(utf-8로 읽히는 파일 없음).",
              "- 산지 표기: 2023-03까지 `경북 영천시`, 2023-04부터 `경상북도 영천시`. 2022-03~2023-03에는 끝에 탭 문자가 붙어 있다. 시도 이름은 줄임말로 맞췄다.", ""]
    lines += ["## 4. 2024-09 이후(C 시기) 품종명 누락의 범위", "",
              "2024-08-24부터 품목명 칸에 `[분류]품종` 대신 분류 이름만 온다(8월 24~31일은 `가지`만 하루 70~90줄, 9월 2일부터 전 품목). "
              "**그 뒤로 품종을 알 수 있는 줄은 0%다**(대상 품목 전체). "
              "분류 이름 하나가 예전의 여러 품목을 품는 경우에는 품목도 정할 수 없어 `(미구분)` 품목으로 따로 두었다: "
              + ", ".join(f"{k}→{v}" for k, v in C_ITEM.items()) + ". 무(열무 포함 여부), 배추(얼갈이·알배기 포함 여부), 감귤(만감류 포함 여부)도 "
              "분류 이름만으로는 알 수 없다.", "",
              "줄 수도 줄었다. 아래는 예전 분류 묶음별로 달마다 줄 수의 가운데값(B: 2022-01~2024-07, C: 2024-09~2026-11)과 그 비율이다. "
              "모든 품목이 같은 비율로 줄지 않았으므로 C는 B의 표본이 아니라 **다른 범위의 자료**(일부 법인이나 일부 거래 방식으로 보이나 파일로는 확인할 수 없음)다.", ""]
    base = {**{k: k for k in set(CATS.values())}}
    back = {v: k for k, v in C_ITEM.items()}
    fold = {"대파": "파", "쪽파": "파", "실파": "파", "파(기타)": "파", "애호박": "호박", "호박(기타)": "호박", "방울토마토": "토마토",
            "풋고추": "고추", "홍고추": "고추", "건고추": "고추", "파프리카": "피망", "단감": "감", "떫은감": "감", "감(가공)": "감",
            "금감": "감귤", "딸기(기타)": "딸기", "포도(기타)": "포도", "돼지감자": "감자", **back}
    d["base"] = d["item"].map(lambda x: fold.get(x, base.get(x, x)))
    m = d[d.month != "2024-08"].groupby(["base", "era", "month"]).agg(n=("n", "sum"), days=("date", "nunique"),
                                                                    varieties=("variety", "nunique")).reset_index()
    med = m.groupby(["base", "era"]).agg(n=("n", "median"), months=("month", "nunique")).unstack()
    table = pd.DataFrame({"분류 묶음": med.index, "B 달 줄 수": med[("n", "B")].round(0).to_numpy(), "C 달 줄 수": med[("n", "C")].round(0).to_numpy()})
    table["C÷B"] = (table["C 달 줄 수"] / table["B 달 줄 수"]).round(3)
    table["B 달 수"], table["C 달 수"] = med[("months", "B")].to_numpy(), med[("months", "C")].to_numpy()
    known = d.assign(k=(d.variety != "") * d.n).groupby(["base", "era"]).agg(k=("k", "sum"), n=("n", "sum"))
    share = (known.k / known.n).unstack().round(3)
    table["품종 아는 비율 A"], table["B"], table["C"] = (table["분류 묶음"].map(share[e]).to_numpy() for e in ("A", "B", "C"))
    lines += [md_table(table.sort_values("C÷B")), "",
              "2024-08 파일은 8월 23일까지 품종명이 있고 줄 수도 B와 같다. 다만 **2024-08-23 하루는 같은 줄이 여러 번 되풀이되어** "
              "`n`이 부풀어 있다(아래 6절). 이 날은 `n_distinct`와 `*_distinct` 값을 쓴다.", ""]
    c_days = d[d.era == "C"].groupby("base").date.nunique()
    all_c = cov[cov.era == "C"].days.sum()
    lines += [f"C 시기 거래일 {int(all_c)}일 가운데 품목별로 값이 있는 날 수: " + ", ".join(f"{k} {v}" for k, v in c_days.sort_values().items()) + ".", ""]
    lines += ["## 5. 단위 환산", "",
              "- 가격은 단위 칸에 적힌 무게(상자·묶음) 하나의 값이다. `price_kg = 가격 ÷ 단위의 kg 수`.",
              "- 단위가 `숫자kg` 꼴이 아니거나 0kg, 1000kg 이상인 줄은 환산하지 않고 `price_unit_median`만 채웠다(`price_kg_*`는 빈칸). "
              "1000kg 이상은 차 단위 거래로 보이며 상자 값과 섞지 않았다.",
              "- 같은 품종이라도 상자 크기(예: 사과 5kg·10kg, 딸기 0.5kg·1kg·2kg)에 따라 kg 값이 다르다. 표는 단위별로 따로 두었으니 합칠 때는 단위를 고른다.", ""]
    units = d.groupby(["item", "unit"]).n.sum().reset_index().sort_values(["item", "n"], ascending=[True, False])
    top = units.groupby("item").head(4).groupby("item").apply(lambda x: ", ".join(f"{u} {n:,}" for u, n in zip(x.unit, x.n)))
    lines += ["품목별로 많이 쓰인 단위(줄 수):", "", md_table(top.rename("단위").reset_index()), ""]
    lines += ["## 6. 이상값 처리", "", "| 해 | 대상 줄 | 가격 0 이하(버림) | 환산 못 함(따로 둠) | 10배 벗어남(버림) | 날짜 오류 |", "|---|---|---|---|---|---|"]
    for s in stats:
        lines.append(f"| {s['year']} | {s['rows']:,} | {s.get('price_le0', 0):,} | {s.get('unit_not_convertible', 0):,} | {s.get('outlier_10x', 0):,} | {s.get('bad_date', 0):,} |")
    wild = collections.Counter()
    for s in stats:
        wild.update(s.get("outlier_by_item", {}))
    lines += ["", "10배 규칙: 같은 품목·구분·품종(variety_std)·달의 kg 값 가운데값(건수 가중)의 1/10보다 작거나 10배보다 큰 줄을 버렸다. "
              "등급 차이(특~등외)는 남기고 단위·가격 입력 오류만 걸러 내려는 느슨한 기준이다. 품목별 버린 줄: "
              + ", ".join(f"{k} {v:,}" for k, v in wild.most_common()) + ".",
              "등급은 원문 그대로다(특(1등), 상(2등), 보통(3등), 4등~8등, 9등(등외), 없음). 친환경구분은 표에 넣지 않고 모두 합쳤다.", ""]
    byday = d.groupby("date").agg(n=("n", "sum"), n_distinct=("n_distinct", "sum"))
    byday["ratio"] = (byday.n / byday.n_distinct).round(2)
    odd = byday[(byday.ratio > 4) & (byday.n > 1000)]
    lines += ["하루 전체에서 줄 수 ÷ 서로 다른 줄 수가 4를 넘는 날(같은 줄이 되풀이된 날): "
              + (", ".join(f"{k.date()} (n {int(r.n):,}, n_distinct {int(r.n_distinct):,}, {r.ratio}배)" for k, r in odd.iterrows()) or "없음") + ".", ""]
    lines += ["## 7. 품목별로 쓸 수 있는 기간", "",
              "거래일 수는 그 시기에 값이 하루라도 있는 날, 품종 수는 `variety_std`의 가짓수(국산)다.", ""]
    use = d[~d.imported].groupby(["item", "era"]).agg(first=("date", "min"), last=("date", "max"), days=("date", "nunique"),
                                                     n=("n", "sum"), varieties=("variety_std", "nunique")).reset_index()
    use["first"], use["last"] = use["first"].dt.date, use["last"].dt.date
    lines += [md_table(use), ""]
    lines += ["판단:", "",
              "- **품종별 값은 2018-06-22~2024-08-23에만 쓸 수 있다.** 2017-11-01~12-18은 한 달 반뿐이고 그 뒤 여섯 달이 비어 있다. 2020-01도 사실상 없다.",
              "- 건수는 A와 B 사이에서 약 두 배로 뛴다(중복을 남기느냐의 차이). 건수를 물량 대신 쓰려면 B만, 또는 `n_distinct`로 A·B를 잇는다. "
              "`n_distinct`도 A→B에서 완전히 이어지는지는 확인하지 못했다(아래 표).",
              "- 2024-09 이후는 품종을 가를 수 없어 품종 전환(사과 아오리→홍로→후지, 배 원황→신고) 연구에 쓸 수 없다. 단일 품종에 가까운 품목(참외, 가지, 당근, 시금치 등)의 "
              "값 수준을 보는 데만 쓸 수 있고, 그때도 건수가 적고 범위가 달라졌다는 점을 적어야 한다.",
              "- 가락시장의 양파·마늘·무·배추·대파 같은 품목은 경매가 아닌 거래(상장예외·정가수의)가 많다고 알려져 있으나 이 파일로는 확인할 수 없다. 이 표의 값은 '파일에 실린 경매 줄'의 값이다.", ""]
    ab = d[(d.month >= "2021-07") & (d.month <= "2022-06")].groupby(["base", "month"]).n_distinct.sum().unstack().fillna(0).astype(int)
    lines += ["A→B 경계에서 달마다 서로 다른 줄 수(`n_distinct`):", "", md_table(ab.reset_index()), ""]
    lines += ["## 8. 품종 표기", "",
              "- `variety`는 원문(분류 대괄호만 뗌), `variety_std`는 같은 품종의 다른 표기를 하나로 모은 이름, `variety_group`은 넓은 묶음(사과 후지계 등)이다. "
              "`kind`는 품목 안에서 섞으면 안 되는 구분(깐마늘·통마늘, 얼갈이·알배기·통배추, 열무·무, 천도·황도·백도, 온주·만감류, 수입 등)이다.",
              "- `garak_variety_season.csv`의 `season_starts`는 45일 넘게 거래가 없다가 다시 나온 첫 날이고, `season_starts_5plus`는 그 뒤 30일 안에서 "
              "서로 다른 줄이 하루 5개 이상 처음 나온 날이다. 원자료 공백(2017-12-19~2018-06-21, 2020-01-03~02-12)이 끝난 뒤 10일 안의 날은 뺐다. "
              "2018년은 6월 22일에 자료가 시작되므로 그 전에 출하가 시작되는 품종의 2018년 시작일은 없다. 저장 물량이 한두 건 나온 날도 잡히므로 5plus 쪽을 먼저 본다.",
              "- 표기 모음과 그 결과는 `garak_names.csv`에 모두 있다. 규칙은 코드의 `classify`에 있다.",
              "- 사과의 후지계(후지·부사, 로얄후지, 미시마, 미얀마, 미야비, 후브락스, 피덱스, 기꾸8)와 조숙후지계(히로사끼, 요까) 묶음, 복숭아의 천도 품종 목록은 "
              "품종 지식으로 정한 것이지 파일에 적힌 것이 아니다. 틀렸으면 `variety_std`로 다시 묶으면 된다.",
              "- 복숭아에서 이름에 황도·백도·천도가 없고 천도 목록에도 없는 품종은 kind를 `미구분`으로 두었다.",
              "- 산지가 외국이면 품목명에 '수입'이 없어도 수입으로 보았다(kind가 `수입…`, imported=True).", ""]
    n_std = season.groupby("item").variety_std.nunique()
    lines += ["품목별 품종(variety_std) 수와 건수 상위 다섯:", ""]
    top5 = season.sort_values("n", ascending=False).groupby("item").head(5).groupby("item").apply(
        lambda x: ", ".join(f"{k}/{v}({n:,})" for k, v, n in zip(x.kind, x.variety_std, x.n)))
    lines += [md_table(pd.DataFrame({"item": n_std.index, "품종 수": n_std.to_numpy(), "상위(구분/품종(건수))": n_std.index.map(top5)})), ""]
    (out / "QUALITY.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zips", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--keep-tmp", action="store_true")
    parser.add_argument("--reuse-tmp", action="store_true", help="이미 읽어 둔 중간 파일을 다시 쓴다")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tmp = args.out / "_tmp"
    if args.reuse_tmp and (tmp / "files.pkl").exists():
        files = pd.read_pickle(tmp / "files.pkl")
    else:
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        jobs = [(str(p), m, str(tmp)) for p in sorted(args.zips.glob("*.zip")) for m in zipfile.ZipFile(p).namelist()]
        with ProcessPoolExecutor(4) as pool:
            files = pd.DataFrame(list(pool.map(read_member, jobs)))
        files.to_pickle(tmp / "files.pkl")
    month_rows, day_rows = collections.Counter(), collections.Counter()
    for a, b in zip(files.month_rows, files.day_rows):
        month_rows.update(a)
        day_rows.update(b)
    days = collections.Counter(k[:6] for k in day_rows)
    coverage = pd.DataFrame({"month": [f"{m[:4]}-{m[4:]}" for m in sorted(month_rows)], "rows": [month_rows[m] for m in sorted(month_rows)],
                             "days": [days[m] for m in sorted(month_rows)]})
    coverage.to_csv(args.out / "garak_coverage_monthly.csv", index=False)
    files.drop(columns=["month_rows", "day_rows"]).to_csv(args.out / "garak_files.csv", index=False)

    names: dict = {}
    dailies, origins, stats = [], [], []
    for year in range(int(files.first_day.min()[:4]), int(files.last_day.max()[:4]) + 1):
        daily, origin, s = tidy(tmp, year, names)
        dailies.append(daily)
        origins.append(origin)
        stats.append(s)
        print(year, f"{s['rows']:,}줄 → {len(daily):,}행", flush=True)
    daily = pd.concat(dailies, ignore_index=True).sort_values(["date", "item", "kind", "variety", "grade", "unit"])
    origin = pd.concat(origins, ignore_index=True)
    order = ["date", "era", "item", "kind", "variety", "variety_std", "variety_group", "category", "imported", "grade", "unit", "unit_kg",
             "n", "n_distinct", "price_kg_median", "price_kg_mean", "price_kg_median_distinct", "price_kg_mean_distinct",
             "price_kg_min", "price_kg_max", "price_unit_median", "price_unit_mean"]
    daily = daily[[c for c in order if c in daily.columns]].reset_index(drop=True)
    daily.to_parquet(args.out / "garak_daily.parquet", index=False)
    origin.to_parquet(args.out / "garak_origin_daily.parquet", index=False)
    origin_monthly(origin, "sido").to_csv(args.out / "garak_origin_monthly.csv", index=False)
    origin_monthly(origin, "sigungu").to_csv(args.out / "garak_origin_sigungu_monthly.csv", index=False)
    used = daily.groupby(["category", "variety", "item", "kind", "variety_std", "variety_group"], observed=True).agg(
        n=("n", "sum"), first_day=("date", "min"), last_day=("date", "max")).reset_index()
    used.sort_values(["item", "kind", "variety_std", "n"], ascending=[True, True, True, False]).to_csv(args.out / "garak_names.csv", index=False)
    season, years = season_tables(daily)
    season.to_csv(args.out / "garak_variety_season.csv", index=False)
    years.to_csv(args.out / "garak_variety_year.csv", index=False)
    quality(args.out, files.drop(columns=["month_rows", "day_rows"]), daily, stats, season, coverage)
    if not args.keep_tmp and not args.reuse_tmp:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"{len(daily):,}행, {daily.item.nunique()}개 품목 → {args.out}")


if __name__ == "__main__":
    main()
