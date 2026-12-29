#!/usr/bin/env python3
"""
Official MSCI / S&P Global Industry Classification Standard (GICS®) Module
Structure effective March 2023+ (11 Sectors, 25 Industry Groups, 74 Industries, 163 Sub-Industries)
Reference: https://www.msci.com/indexes/index-resources/gics

Provides free, rate-limit-resilient GICS resolution for US equities:
  1. Official S&P Composite 1500 GICS tables (S&P 500 + S&P 400 + S&P 600)
  2. Yahoo Finance (yfinance / yahooquery) -> MSCI GICS Sub-Industry crosswalk
  3. NASDAQ Official Stock Screener bulk JSON (~7,000 US tickers) -> MSCI GICS crosswalk
"""

from __future__ import annotations

import re
import sys
import threading
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import requests

# ---------------------------------------------------------------------------
# 11 Official MSCI GICS Sectors (2-digit codes)
# ---------------------------------------------------------------------------
GICS_SECTORS: Dict[str, str] = {
    "10": "Energy",
    "15": "Materials",
    "20": "Industrials",
    "25": "Consumer Discretionary",
    "30": "Consumer Staples",
    "35": "Health Care",
    "40": "Financials",
    "45": "Information Technology",
    "50": "Communication Services",
    "55": "Utilities",
    "60": "Real Estate",
}

# ---------------------------------------------------------------------------
# 25 Official MSCI GICS Industry Groups (4-digit codes, 2023+ revision)
# ---------------------------------------------------------------------------
GICS_INDUSTRY_GROUPS: Dict[str, str] = {
    "1010": "Energy",
    "1510": "Materials",
    "2010": "Capital Goods",
    "2020": "Commercial & Professional Services",
    "2030": "Transportation",
    "2510": "Automobiles & Components",
    "2520": "Consumer Durables & Apparel",
    "2530": "Consumer Services",
    "2550": "Consumer Discretionary Distribution & Retail",
    "3010": "Consumer Staples Distribution & Retail",
    "3020": "Food, Beverage & Tobacco",
    "3030": "Household & Personal Products",
    "3510": "Health Care Equipment & Services",
    "3520": "Pharmaceuticals, Biotechnology & Life Sciences",
    "4010": "Banks",
    "4020": "Financial Services",
    "4030": "Insurance",
    "4510": "Software & Services",
    "4520": "Technology Hardware & Equipment",
    "4530": "Semiconductors & Semiconductor Equipment",
    "5010": "Telecommunication Services",
    "5020": "Media & Entertainment",
    "5510": "Utilities",
    "6010": "Equity Real Estate Investment Trusts (REITs)",
    "6020": "Real Estate Management & Development",
}

# ---------------------------------------------------------------------------
# 74 Official MSCI GICS Industries (6-digit codes, Level 3, 2023+ revision)
# ---------------------------------------------------------------------------
GICS_INDUSTRIES: Dict[str, str] = {
    "101010": "Energy Equipment & Services",
    "101020": "Oil, Gas & Consumable Fuels",
    "151010": "Chemicals",
    "151020": "Construction Materials",
    "151030": "Containers & Packaging",
    "151040": "Metals & Mining",
    "151050": "Paper & Forest Products",
    "201010": "Aerospace & Defense",
    "201020": "Building Products",
    "201030": "Construction & Engineering",
    "201040": "Electrical Equipment",
    "201050": "Industrial Conglomerates",
    "201060": "Machinery",
    "201070": "Trading Companies & Distributors",
    "202010": "Commercial Services & Supplies",
    "202020": "Professional Services",
    "203010": "Air Freight & Logistics",
    "203020": "Passenger Airlines",
    "203030": "Marine Transportation",
    "203040": "Ground Transportation",
    "203050": "Transportation Infrastructure",
    "251010": "Automobile Components",
    "251020": "Automobiles",
    "252010": "Household Durables",
    "252020": "Leisure Products",
    "252030": "Textiles, Apparel & Luxury Goods",
    "253010": "Hotels, Restaurants & Leisure",
    "253020": "Diversified Consumer Services",
    "255010": "Distributors",
    "255030": "Broadline Retail",
    "255040": "Specialty Retail",
    "301010": "Consumer Staples Distribution & Retail",
    "302010": "Beverages",
    "302020": "Food Products",
    "302030": "Tobacco",
    "303010": "Household Products",
    "303020": "Personal Care Products",
    "351010": "Health Care Equipment & Supplies",
    "351020": "Health Care Providers & Services",
    "351030": "Health Care Technology",
    "352010": "Biotechnology",
    "352020": "Pharmaceuticals",
    "352030": "Life Sciences Tools & Services",
    "401010": "Banks",
    "402010": "Financial Services",
    "402020": "Consumer Finance",
    "402030": "Capital Markets",
    "402040": "Mortgage Real Estate Investment Trusts (REITs)",
    "403010": "Insurance",
    "451020": "IT Services",
    "451030": "Software",
    "452010": "Communications Equipment",
    "452020": "Technology Hardware, Storage & Peripherals",
    "452030": "Electronic Equipment, Instruments & Components",
    "453010": "Semiconductors & Semiconductor Equipment",
    "501010": "Diversified Telecommunication Services",
    "501020": "Wireless Telecommunication Services",
    "502010": "Media",
    "502020": "Entertainment",
    "502030": "Interactive Media & Services",
    "551010": "Electric Utilities",
    "551020": "Gas Utilities",
    "551030": "Multi-Utilities",
    "551040": "Water Utilities",
    "551050": "Independent Power and Renewable Electricity Producers",
    "601010": "Diversified REITs",
    "601025": "Industrial REITs",
    "601030": "Hotel & Resort REITs",
    "601040": "Office REITs",
    "601050": "Health Care REITs",
    "601060": "Residential REITs",
    "601070": "Retail REITs",
    "601080": "Specialized REITs",
    "602010": "Real Estate Management & Development",
}


def get_gics_industry_from_code(code: str) -> Tuple[str, str]:
    """Return (6-digit industry_code, official Level-3 Industry name) from any 6- or 8-digit GICS code."""
    c6 = (code or "").strip()[:6]
    if c6 in GICS_INDUSTRIES:
        return c6, GICS_INDUSTRIES[c6]
    return "", ""

# ---------------------------------------------------------------------------
# 163 Official MSCI GICS Sub-Industries (8-digit codes, 2023+ revision)
# Hierarchy is encoded directly in the 8-digit code:
#   sector_code         = code[:2]
#   industry_group_code = code[:4]
#   industry_code       = code[:6]
# ---------------------------------------------------------------------------
GICS_SUB_INDUSTRIES: Dict[str, str] = {
    # 10 Energy (7)
    "10101010": "Oil & Gas Drilling",
    "10101020": "Oil & Gas Equipment & Services",
    "10102010": "Integrated Oil & Gas",
    "10102020": "Oil & Gas Exploration & Production",
    "10102030": "Oil & Gas Refining & Marketing",
    "10102040": "Oil & Gas Storage & Transportation",
    "10102050": "Coal & Consumable Fuels",
    # 15 Materials (17)
    "15101010": "Commodity Chemicals",
    "15101020": "Diversified Chemicals",
    "15101030": "Fertilizers & Agricultural Chemicals",
    "15101040": "Industrial Gases",
    "15101050": "Specialty Chemicals",
    "15102010": "Construction Materials",
    "15103010": "Metal, Glass & Plastic Containers",
    "15103020": "Paper & Plastic Packaging Products & Materials",
    "15104010": "Aluminum",
    "15104020": "Diversified Metals & Mining",
    "15104025": "Copper",
    "15104030": "Gold",
    "15104040": "Precious Metals & Minerals",
    "15104045": "Silver",
    "15104050": "Steel",
    "15105010": "Forest Products",
    "15105020": "Paper Products",
    # 20 Industrials (27)
    "20101010": "Aerospace & Defense",
    "20102010": "Building Products",
    "20103010": "Construction & Engineering",
    "20104010": "Electrical Components & Equipment",
    "20104020": "Heavy Electrical Equipment",
    "20105010": "Industrial Conglomerates",
    "20106010": "Construction Machinery & Heavy Transportation Equipment",
    "20106015": "Agricultural & Farm Machinery",
    "20106020": "Industrial Machinery & Supplies & Components",
    "20107010": "Trading Companies & Distributors",
    "20201010": "Commercial Printing",
    "20201050": "Environmental & Facilities Services",
    "20201060": "Office Services & Supplies",
    "20201070": "Diversified Support Services",
    "20201080": "Security & Alarm Services",
    "20202010": "Human Resource & Employment Services",
    "20202020": "Research & Consulting Services",
    "20202030": "Data Processing & Outsourced Services",
    "20301010": "Air Freight & Logistics",
    "20302010": "Passenger Airlines",
    "20303010": "Marine Transportation",
    "20304010": "Rail Transportation",
    "20304030": "Cargo Ground Transportation",
    "20304040": "Passenger Ground Transportation",
    "20305010": "Airport Services",
    "20305020": "Highways & Railtracks",
    "20305030": "Marine Ports & Services",
    # 25 Consumer Discretionary (27)
    "25101010": "Automotive Parts & Equipment",
    "25101020": "Tires & Rubber",
    "25102010": "Automobile Manufacturers",
    "25102020": "Motorcycle Manufacturers",
    "25201010": "Consumer Electronics",
    "25201020": "Home Furnishings",
    "25201030": "Homebuilding",
    "25201040": "Household Appliances",
    "25201050": "Housewares & Specialties",
    "25202010": "Leisure Products",
    "25203010": "Apparel, Accessories & Luxury Goods",
    "25203020": "Footwear",
    "25203030": "Textiles",
    "25301010": "Casinos & Gaming",
    "25301020": "Hotels, Resorts & Cruise Lines",
    "25301030": "Leisure Facilities",
    "25301040": "Restaurants",
    "25302010": "Education Services",
    "25302020": "Specialized Consumer Services",
    "25501010": "Distributors",
    "25503030": "Broadline Retail",
    "25504010": "Apparel Retail",
    "25504020": "Computer & Electronics Retail",
    "25504030": "Home Improvement Retail",
    "25504040": "Other Specialty Retail",
    "25504050": "Automotive Retail",
    "25504060": "Homefurnishing Retail",
    # 30 Consumer Staples (12)
    "30101010": "Drug Retail",
    "30101020": "Food Distributors",
    "30101030": "Food Retail",
    "30101040": "Consumer Staples Merchandise Retail",
    "30201010": "Brewers",
    "30201020": "Distillers & Vintners",
    "30201030": "Soft Drinks & Non-alcoholic Beverages",
    "30202010": "Agricultural Products & Services",
    "30202030": "Packaged Foods & Meats",
    "30203010": "Tobacco",
    "30301010": "Household Products",
    "30302010": "Personal Care Products",
    # 35 Health Care (10)
    "35101010": "Health Care Equipment",
    "35101020": "Health Care Supplies",
    "35102010": "Health Care Distributors",
    "35102015": "Health Care Services",
    "35102020": "Health Care Facilities",
    "35102030": "Managed Health Care",
    "35103010": "Health Care Technology",
    "35201010": "Biotechnology",
    "35202010": "Pharmaceuticals",
    "35203010": "Life Sciences Tools & Services",
    # 40 Financials (18)
    "40101010": "Diversified Banks",
    "40101015": "Regional Banks",
    "40201020": "Diversified Financial Services",
    "40201030": "Multi-Sector Holdings",
    "40201040": "Specialized Finance",
    "40201050": "Commercial & Residential Mortgage Finance",
    "40201060": "Transaction & Payment Processing Services",
    "40202010": "Consumer Finance",
    "40203010": "Asset Management & Custody Banks",
    "40203020": "Investment Banking & Brokerage",
    "40203030": "Diversified Capital Markets",
    "40203040": "Financial Exchanges & Data",
    "40204010": "Mortgage REITs",
    "40301010": "Insurance Brokers",
    "40301020": "Life & Health Insurance",
    "40301030": "Multi-line Insurance",
    "40301040": "Property & Casualty Insurance",
    "40301050": "Reinsurance",
    # 45 Information Technology (12)
    "45102010": "IT Consulting & Other Services",
    "45102030": "Internet Services & Infrastructure",
    "45103010": "Application Software",
    "45103020": "Systems Software",
    "45201020": "Communications Equipment",
    "45202030": "Technology Hardware, Storage & Peripherals",
    "45203010": "Electronic Equipment & Instruments",
    "45203015": "Electronic Components",
    "45203020": "Electronic Manufacturing Services",
    "45203030": "Technology Distributors",
    "45301010": "Semiconductor Materials & Equipment",
    "45301020": "Semiconductors",
    # 50 Communication Services (10)
    "50101010": "Alternative Carriers",
    "50101020": "Integrated Telecommunication Services",
    "50102010": "Wireless Telecommunication Services",
    "50201010": "Advertising",
    "50201020": "Broadcasting",
    "50201030": "Cable & Satellite",
    "50201040": "Publishing",
    "50202010": "Movies & Entertainment",
    "50202020": "Interactive Home Entertainment",
    "50203010": "Interactive Media & Services",
    # 55 Utilities (6)
    "55101010": "Electric Utilities",
    "55102010": "Gas Utilities",
    "55103010": "Multi-Utilities",
    "55104010": "Water Utilities",
    "55105010": "Independent Power Producers & Energy Traders",
    "55105020": "Renewable Electricity",
    # 60 Real Estate (17)
    "60101010": "Diversified REITs",
    "60102510": "Industrial REITs",
    "60103010": "Hotel & Resort REITs",
    "60104010": "Office REITs",
    "60105010": "Health Care REITs",
    "60106010": "Multi-Family Residential REITs",
    "60106020": "Single-Family Residential REITs",
    "60107010": "Retail REITs",
    "60108010": "Other Specialized REITs",
    "60108020": "Self-Storage REITs",
    "60108030": "Telecom Tower REITs",
    "60108040": "Timber REITs",
    "60108050": "Data Center REITs",
    "60201010": "Diversified Real Estate Activities",
    "60201020": "Real Estate Operating Companies",
    "60201030": "Real Estate Development",
    "60201040": "Real Estate Services",
}


def _norm_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


# Reverse lookup: normalized official GICS Sub-Industry name -> 8-digit code
_SUBIND_NAME_TO_CODE: Dict[str, str] = {
    _norm_key(name): code for code, name in GICS_SUB_INDUSTRIES.items()
}
# Common historical/variant GICS Sub-Industry spellings from S&P tables
_GICS_SUBIND_ALIASES: Dict[str, str] = {
    "airlines": "20302010",
    "passenger airlines": "20302010",
    "marine": "20303010",
    "railroads": "20304010",
    "trucking": "20304030",
    "internet direct marketing retail": "25503030",
    "general merchandise stores": "25503030",
    "department stores": "25503030",
    "hypermarkets super centers": "30101040",
    "specialty stores": "25504040",
    "auto parts equipment": "25101010",
    "industrial machinery": "20106020",
    "construction machinery heavy trucks": "20106010",
    "agricultural products": "30202010",
    "soft drinks": "30201030",
    "personal products": "30302010",
    "specialized reits": "60108010",
    "residential reits": "60106010",
    "semiconductor equipment": "45301010",
    "data processing outsourced services": "20202030",
    "thrifts mortgage finance": "40201050",
    "other diversified financial services": "40201020",
    "paper packaging": "15103020",
    "metal glass containers": "15103010",
    "health care equipment": "35101010",
}
for _alias, _code in _GICS_SUBIND_ALIASES.items():
    _SUBIND_NAME_TO_CODE.setdefault(_norm_key(_alias), _code)


# ---------------------------------------------------------------------------
# Comprehensive Yahoo Finance / Morningstar -> Official MSCI GICS Crosswalk
# ---------------------------------------------------------------------------
_EXTERNAL_INDUSTRY_TO_GICS: Dict[str, str] = {
    # Information Technology (45)
    "software infrastructure": "45103020",
    "software application": "45103010",
    "computer software prepackaged software": "45103010",
    "computer software programming data processing": "45102010",
    "edp services": "45102010",
    "information technology services": "45102010",
    "internet services infrastructure": "45102030",
    "semiconductors": "45301020",
    "semiconductor equipment materials": "45301010",
    "semiconductor memory": "45301020",
    "communication equipment": "45201020",
    "telecommunications equipment": "45201020",
    "computer hardware": "45202030",
    "computer manufacturing": "45202030",
    "computer peripheral equipment": "45202030",
    "electronic components": "45203015",
    "electronics distribution": "45203030",
    "scientific technical instruments": "45203010",
    "electrical products": "20104010",
    "solar": "45301010",
    # Health Care (35)
    "biotechnology": "35201010",
    "biotechnology biological products no diagnostic substances": "35201010",
    "biotechnology in vitro in vivo diagnostic substances": "35203010",
    "biotechnology electromedical electrotherapeutic apparatus": "35101010",
    "biotechnology pharmaceutical preparations": "35202010",
    "drug manufacturers general": "35202010",
    "drug manufacturers specialty generic": "35202010",
    "major pharmaceuticals": "35202010",
    "pharmaceuticals": "35202010",
    "medical devices": "35101010",
    "medical instruments supplies": "35101010",
    "medical dental instruments": "35101010",
    "medical specialities": "35101020",
    "diagnostics research": "35203010",
    "medical care facilities": "35102020",
    "hospital nursing management": "35102020",
    "healthcare plans": "35102030",
    "managed health care": "35102030",
    "health information services": "35103010",
    "medical distribution": "35102010",
    "pharmaceutical retail": "30101010",
    "other pharmaceuticals": "35202010",
    "ophthalmic goods": "35101020",
    # Industrials (20)
    "aerospace defense": "20101010",
    "aerospace": "20101010",
    "ordnance and accessories": "20101010",
    "building products equipment": "20102010",
    "engineering construction": "20103010",
    "electrical equipment parts": "20104010",
    "conglomerates": "20105010",
    "farm heavy construction machinery": "20106010",
    "specialty industrial machinery": "20106020",
    "industrial machinery components": "20106020",
    "metal fabrication": "20106020",
    "tools accessories": "20106020",
    "industrial distribution": "20107010",
    "pollution treatment controls": "20201050",
    "waste management": "20201050",
    "security protection services": "20201080",
    "business equipment supplies": "20201060",
    "specialty business services": "20201070",
    "diversified commercial services": "20201070",
    "staffing employment services": "20202010",
    "consulting services": "20202020",
    "integrated freight logistics": "20301010",
    "air freight delivery services": "20301010",
    "airlines": "20302010",
    "marine shipping": "20303010",
    "marine transportation": "20303010",
    "railroads": "20304010",
    "trucking": "20304030",
    "rental leasing services": "20107010",
    "infrastructure operations": "20305020",
    "transportation services": "20301010",
    # Energy (10)
    "oil gas drilling": "10101010",
    "oil gas equipment services": "10101020",
    "oilfield services equipment": "10101020",
    "oil gas integrated": "10102010",
    "integrated oil companies": "10102010",
    "oil gas e p": "10102020",
    "oil gas production": "10102020",
    "oil gas refining marketing": "10102030",
    "oil refining marketing": "10102030",
    "oil gas midstream": "10102040",
    "natural gas distribution": "55102010",
    "oil gas transmission": "10102040",
    "thermal coal": "10102050",
    "coal mining": "10102050",
    "uranium": "10102050",
    # Materials (15)
    "chemicals": "15101010",
    "major chemicals": "15101020",
    "agricultural inputs": "15101030",
    "agricultural chemicals": "15101030",
    "specialty chemicals": "15101050",
    "building materials": "15102010",
    "packaging containers": "15103010",
    "containers packaging": "15103020",
    "aluminum": "15104010",
    "copper": "15104025",
    "gold": "15104030",
    "silver": "15104045",
    "other precious metals mining": "15104040",
    "precious metals": "15104040",
    "other industrial metals mining": "15104020",
    "metal mining": "15104020",
    "steel": "15104050",
    "steel iron ore": "15104050",
    "coking coal": "15104050",
    "lumber wood production": "15105010",
    "paper paper products": "15105020",
    # Consumer Discretionary (25)
    "auto parts": "25101010",
    "auto parts o e m": "25101010",
    "auto manufacturers": "25102010",
    "auto manufacturing": "25102010",
    "recreational vehicles": "25102010",
    "consumer electronics": "25201010",
    "furnishings fixtures appliances": "25201020",
    "home furnishings": "25201020",
    "residential construction": "25201030",
    "homebuilding": "25201030",
    "leisure": "25202010",
    "recreational products toys": "25202010",
    "apparel manufacturing": "25203010",
    "luxury goods": "25203010",
    "footwear accessories": "25203020",
    "textile manufacturing": "25203030",
    "gambling": "25301010",
    "resorts casinos": "25301010",
    "lodging": "25301020",
    "hotels resorts": "25301020",
    "travel services": "25301020",
    "restaurants": "25301040",
    "education training services": "25302010",
    "personal services": "25302020",
    "internet retail": "25503030",
    "catalog specialty distribution": "25503030",
    "department stores": "25503030",
    "apparel retail": "25504010",
    "clothing shoe accessory stores": "25504010",
    "electronics computer distribution": "45203030",
    "home improvement retail": "25504030",
    "specialty retail": "25504040",
    "auto truck dealerships": "25504050",
    # Consumer Staples (30)
    "discount stores": "30101040",
    "grocery stores": "30101030",
    "food chains": "30101030",
    "food distribution": "30101020",
    "beverages brewers": "30201010",
    "beverages wineries distilleries": "30201020",
    "beverages non alcoholic": "30201030",
    "beverages production distribution": "30201030",
    "farm products": "30202010",
    "packaged foods": "30202030",
    "confectioners": "30202030",
    "meat poultry fish": "30202030",
    "tobacco": "30203010",
    "household personal products": "30301010",
    "package goods cosmetics": "30302010",
    # Financials (40)
    "banks diversified": "40101010",
    "major banks": "40101010",
    "banks regional": "40101015",
    "commercial banks": "40101015",
    "savings institutions": "40101015",
    "credit services": "40202010",
    "finance consumer services": "40202010",
    "mortgage finance": "40201050",
    "financial data stock exchanges": "40203040",
    "asset management": "40203010",
    "investment managers": "40203010",
    "capital markets": "40203020",
    "investment bankers brokers service": "40203020",
    "financial conglomerates": "40201030",
    "insurance brokers": "40301010",
    "insurance life": "40301020",
    "life insurance": "40301020",
    "insurance diversified": "40301030",
    "insurance property casualty": "40301040",
    "property casualty insurers": "40301040",
    "insurance specialty": "40301040",
    "specialty insurers": "40301040",
    "insurance reinsurance": "40301050",
    "reit mortgage": "40204010",
    # Communication Services (50)
    "telecom services": "50101020",
    "telecommunications equipment": "45201020",
    "advertising agencies": "50201010",
    "advertising": "50201010",
    "broadcasting": "50201020",
    "television services": "50201020",
    "cable satellite": "50201030",
    "publishing": "50201040",
    "newspapers magazines": "50201040",
    "entertainment": "50202010",
    "movies entertainment": "50202010",
    "electronic gaming multimedia": "50202020",
    "internet content information": "50203010",
    # Utilities (55)
    "utilities regulated electric": "55101010",
    "electric utilities central": "55101010",
    "utilities regulated gas": "55102010",
    "utilities diversified": "55103010",
    "utilities regulated water": "55104010",
    "water supply": "55104010",
    "utilities independent power producers": "55105010",
    "power generation": "55105010",
    "utilities renewable": "55105020",
    # Real Estate (60)
    "reit diversified": "60101010",
    "reit industrial": "60102510",
    "reit hotel motel": "60103010",
    "reit office": "60104010",
    "reit healthcare facilities": "60105010",
    "reit residential": "60106010",
    "reit retail": "60107010",
    "reit specialty": "60108010",
    "real estate investment trusts": "60101010",
    "real estate diversified": "60201010",
    "real estate development": "60201030",
    "real estate services": "60201040",
    "real estate": "60201020",
}

# Sector name normalization (Yahoo / NASDAQ / legacy -> Official MSCI GICS Sector Code)
_SECTOR_NAME_TO_CODE: Dict[str, str] = {
    "energy": "10",
    "materials": "15",
    "basic materials": "15",
    "industrials": "20",
    "capital goods": "20",
    "transportation": "20",
    "consumer discretionary": "25",
    "consumer cyclical": "25",
    "consumer services": "25",
    "consumer staples": "30",
    "consumer defensive": "30",
    "consumer non durables": "30",
    "health care": "35",
    "healthcare": "35",
    "financials": "40",
    "financial services": "40",
    "finance": "40",
    "information technology": "45",
    "technology": "45",
    "communication services": "50",
    "telecommunications": "50",
    "utilities": "55",
    "real estate": "60",
}

# Fallback default Sub-Industry code when only sector is known
_SECTOR_DEFAULT_SUBIND: Dict[str, str] = {
    "10": "10102020",
    "15": "15101050",
    "20": "20106020",
    "25": "25504040",
    "30": "30202030",
    "35": "35202010",
    "40": "40201020",
    "45": "45103010",
    "50": "50202010",
    "55": "55101010",
    "60": "60101010",
}


@dataclass(frozen=True)
class GicsClassification:
    sector: str
    industry_group: str
    sub_industry: str
    sub_industry_code: str
    industry_group_code: str
    sector_code: str
    source: str

    @property
    def is_known(self) -> bool:
        return self.sector != "Unknown" and self.sub_industry != "Unknown"


def from_gics_code(code: str, source: str = "msci_gics") -> GicsClassification:
    """Build a verified 4-tier MSCI GICS classification from an official 8-digit code."""
    c = str(code or "").strip()
    if c not in GICS_SUB_INDUSTRIES:
        return GicsClassification("Unknown", "Unknown", "Unknown", "", "", "", source)
    sec_code = c[:2]
    grp_code = c[:4]
    return GicsClassification(
        sector=GICS_SECTORS[sec_code],
        industry_group=GICS_INDUSTRY_GROUPS[grp_code],
        sub_industry=GICS_SUB_INDUSTRIES[c],
        sub_industry_code=c,
        industry_group_code=grp_code,
        sector_code=sec_code,
        source=source,
    )


def map_text_to_gics(
    raw_sector: str = "",
    raw_industry: str = "",
    source: str = "msci_gics_map",
) -> GicsClassification:
    """
    Deterministically map an industry/sector label (official GICS, Yahoo Finance,
    NASDAQ Screener, or legacy SIC description) into the official MSCI GICS® 4-tier
    taxonomy (11 Sectors / 25 Industry Groups / 163 Sub-Industries).
    """
    nk_ind = _norm_key(raw_industry)
    nk_sec = _norm_key(raw_sector)

    # 1. Exact official MSCI GICS Sub-Industry match
    if nk_ind in _SUBIND_NAME_TO_CODE:
        return from_gics_code(_SUBIND_NAME_TO_CODE[nk_ind], source=source)

    # 2. Direct Yahoo / NASDAQ crosswalk match
    if nk_ind in _EXTERNAL_INDUSTRY_TO_GICS:
        return from_gics_code(_EXTERNAL_INDUSTRY_TO_GICS[nk_ind], source=source)

    # 3. Keyword rules aligned to MSCI GICS 2023+ Sub-Industry definitions
    combo = f"{nk_ind} {nk_sec}".strip()
    if nk_ind and nk_ind != "unknown":
        keyword_rules = [
            # Real Estate & REITs
            (("data center", "reit"), "60108050"),
            (("self storage", "reit"), "60108020"),
            (("telecom", "tower"), "60108030"),
            (("health care", "reit"), "60105010"),
            (("industrial", "reit"), "60102510"),
            (("retail", "reit"), "60107010"),
            (("office", "reit"), "60104010"),
            (("residential", "reit"), "60106010"),
            (("hotel", "reit"), "60103010"),
            (("mortgage", "reit"), "40204010"),
            (("real estate investment trust",), "60101010"),
            (("reit",), "60101010"),
            (("real estate",), "60201040"),
            # Health Care (35)
            (("biological product",), "35201010"),
            (("biotech",), "35201010"),
            (("pharmaceutical",), "35202010"),
            (("medicinal",), "35202010"),
            (("surgical",), "35101010"),
            (("medical instrument",), "35101010"),
            (("medical device",), "35101010"),
            (("electromedical",), "35101010"),
            (("hospital",), "35102020"),
            (("outpatient",), "35102020"),
            (("diagnostic",), "35203010"),
            (("life science",), "35203010"),
            (("health", "service"), "35102015"),
            (("health", "tech"), "35103010"),
            (("health", "plan"), "35102030"),
            (("dental",), "35101020"),
            # Information Technology (45)
            (("semiconductor", "equipment"), "45301010"),
            (("semiconductor",), "45301020"),
            (("cybersecurity",), "45103020"),
            (("systems software",), "45103020"),
            (("prepackaged software",), "45103010"),
            (("application software",), "45103010"),
            (("software",), "45103010"),
            (("computer programming",), "45102010"),
            (("computer processing",), "45102030"),
            (("data preparation",), "45102030"),
            (("communications equipment",), "45201020"),
            (("communication equipment",), "45201020"),
            (("computer", "peripheral"), "45202030"),
            (("computer", "hardware"), "45202030"),
            (("measuring", "instrument"), "45203010"),
            (("meas", "testing"), "45203010"),
            (("industrial instruments",), "45203010"),
            (("electronic component",), "45203015"),
            # Communication Services (50)
            (("television", "broadcast"), "50201020"),
            (("radio", "tv"), "50201020"),
            (("broadcast",), "50201020"),
            (("cable",), "50201030"),
            (("advertis",), "50201010"),
            (("amusement",), "50202010"),
            (("entertainment",), "50202010"),
            (("motion picture",), "50202010"),
            (("gaming",), "50202020"),
            (("interactive media",), "50203010"),
            (("publish",), "50201040"),
            (("wireless", "telecom"), "50102010"),
            (("telecom",), "50101020"),
            # Energy (10)
            (("oil", "drilling"), "10101010"),
            (("oil", "field"), "10101020"),
            (("oil", "equipment"), "10101020"),
            (("oil", "exploration"), "10102020"),
            (("crude petroleum",), "10102020"),
            (("refining",), "10102030"),
            (("natural gas transmission",), "10102040"),
            (("pipeline",), "10102040"),
            (("midstream",), "10102040"),
            (("coal",), "10102050"),
            # Industrials (20)
            (("deep sea", "freight"), "20303010"),
            (("marine", "transport"), "20303010"),
            (("marine", "shipping"), "20303010"),
            (("water transportation",), "20303010"),
            (("freight", "cargo"), "20301010"),
            (("air freight",), "20301010"),
            (("airline",), "20302010"),
            (("railroad",), "20304010"),
            (("trucking",), "20304030"),
            (("transportation services",), "20301010"),
            (("ordnance",), "20101010"),
            (("aerospace",), "20101010"),
            (("defense",), "20101010"),
            (("aircraft",), "20101010"),
            (("special industry machinery",), "20106020"),
            (("machinery",), "20106020"),
            (("electrical", "machinery"), "20104010"),
            (("electrical", "equipment"), "20104010"),
            (("nonresidential", "bldg"), "20103010"),
            (("heavy construction",), "20103010"),
            (("engineering",), "20103010"),
            (("business service",), "20201070"),
            (("commercial service",), "20201070"),
            (("environmental",), "20201050"),
            (("security", "alarm"), "20201080"),
            (("employment",), "20202010"),
            (("consulting",), "20202020"),
            (("data processing",), "20202030"),
            # Financials (40)
            (("payment", "processing"), "40201060"),
            (("transaction", "processing"), "40201060"),
            (("regional bank",), "40101015"),
            (("commercial bank",), "40101015"),
            (("national bank",), "40101010"),
            (("bank",), "40101015"),
            (("insurance", "broker"), "40301010"),
            (("life", "insurance"), "40301020"),
            (("reinsurance",), "40301050"),
            (("insurance",), "40301040"),
            (("asset management",), "40203010"),
            (("brokerage",), "40203020"),
            (("investment", "bank"), "40203020"),
            (("exchange",), "40203040"),
            (("consumer finance",), "40202010"),
            (("mortgage",), "40201050"),
            # Consumer Discretionary (25)
            (("residential bldg",), "25201030"),
            (("homebuild",), "25201030"),
            (("catalog", "mail"), "25503030"),
            (("broadline", "retail"), "25503030"),
            (("apparel", "retail"), "25504010"),
            (("home improvement",), "25504030"),
            (("auto", "dealer"), "25504050"),
            (("motor vehicle",), "25102010"),
            (("auto", "part"), "25101010"),
            (("restaurant",), "25301040"),
            (("eating place",), "25301040"),
            (("hotel",), "25301020"),
            (("casino",), "25301010"),
            (("apparel",), "25203010"),
            (("footwear",), "25203020"),
            (("education",), "25302010"),
            (("retail",), "25504040"),
            # Consumer Staples (30)
            (("grocery",), "30101030"),
            (("supermarket",), "30101030"),
            (("food", "distributor"), "30101020"),
            (("beverage",), "30201030"),
            (("tobacco",), "30203010"),
            (("packaged food",), "30202030"),
            (("food",), "30202030"),
            (("cosmetic",), "30302010"),
            (("household product",), "30301010"),
            # Materials (15)
            (("gold",), "15104030"),
            (("silver",), "15104045"),
            (("copper",), "15104025"),
            (("steel",), "15104050"),
            (("aluminum",), "15104010"),
            (("mining",), "15104020"),
            (("chemical",), "15101050"),
            (("packaging",), "15103020"),
            (("paper",), "15105020"),
            (("lumber",), "15105010"),
            # Utilities (55)
            (("electric", "utilit"), "55101010"),
            (("gas", "utilit"), "55102010"),
            (("water", "utilit"), "55104010"),
            (("renewable", "electric"), "55105020"),
            (("power", "producer"), "55105010"),
            (("utilit",), "55103010"),
        ]
        for tokens, code in keyword_rules:
            if all(tok in combo for tok in tokens):
                return from_gics_code(code, source=source)

    # 4. Sector-level fallback into default official GICS Sub-Industry
    sec_code = _SECTOR_NAME_TO_CODE.get(nk_sec)
    if sec_code and sec_code in _SECTOR_DEFAULT_SUBIND:
        return from_gics_code(_SECTOR_DEFAULT_SUBIND[sec_code], source=source)

    return GicsClassification("Unknown", "Unknown", "Unknown", "", "", "", source)


# ---------------------------------------------------------------------------
# Live Free GICS Data Sources (Thread-Safe In-Memory Caches)
#   1) S&P Composite 1500 (S&P 500 + 400 + 600) Official GICS Tables
#   2) NASDAQ Official Bulk Stock Screener JSON (~7,000 US Stocks & ADRs)
# ---------------------------------------------------------------------------
_SP1500_CACHE: Optional[Dict[str, GicsClassification]] = None
_SP1500_LOCK = threading.Lock()

_NASDAQ_GICS_CACHE: Optional[Dict[str, GicsClassification]] = None
_NASDAQ_GICS_LOCK = threading.Lock()

_WIKI_HEADERS = {
    "User-Agent": "DriveMomentumScreener/2.3 (https://github.com/sakuragihina2502-byte/drive-screener)",
}


def _get_sp1500_gics_map(timeout: int = 20) -> Dict[str, GicsClassification]:
    """
    Fetch official S&P/MSCI GICS Sector & Sub-Industry mappings for S&P 500,
    S&P MidCap 400, and S&P SmallCap 600 (~1,500 US stocks). Cached in memory.
    """
    global _SP1500_CACHE
    if _SP1500_CACHE is not None:
        return _SP1500_CACHE

    with _SP1500_LOCK:
        if _SP1500_CACHE is not None:
            return _SP1500_CACHE

        mapping: Dict[str, GicsClassification] = {}
        try:
            import pandas as pd
            from io import StringIO
        except Exception:
            _SP1500_CACHE = mapping
            return _SP1500_CACHE

        urls = [
            ("sp500", "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"),
            ("sp400", "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies"),
            ("sp600", "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies"),
        ]
        for label, url in urls:
            try:
                resp = requests.get(url, headers=_WIKI_HEADERS, timeout=timeout)
                resp.raise_for_status()
                tables = pd.read_html(StringIO(resp.text))
                if not tables:
                    continue
                df = tables[0]
                cols = {str(c).strip().lower(): c for c in df.columns}
                sym_col = cols.get("symbol") or cols.get("ticker symbol")
                sec_col = cols.get("gics sector")
                sub_col = cols.get("gics sub-industry")
                if not sym_col or not sub_col:
                    continue
                for _, row in df.iterrows():
                    raw_sym = str(row[sym_col]).strip().upper()
                    raw_sec = str(row[sec_col]).strip() if sec_col else ""
                    raw_sub = str(row[sub_col]).strip()
                    if not raw_sym or raw_sym == "NAN":
                        continue
                    gics = map_text_to_gics(raw_sec, raw_sub, source=f"msci_gics_{label}")
                    if gics.is_known:
                        mapping[raw_sym] = gics
                        if "." in raw_sym:
                            mapping.setdefault(raw_sym.replace(".", "-"), gics)
                        if "-" in raw_sym:
                            mapping.setdefault(raw_sym.replace("-", "."), gics)
            except Exception as exc:
                print(f"[WARN] S&P {label} GICS table load failed: {exc}", file=sys.stderr)

        if mapping:
            print(f"[INFO] Loaded official S&P 1500 MSCI GICS table: {len(mapping):,} symbols.")
        _SP1500_CACHE = mapping
        return _SP1500_CACHE


def _get_nasdaq_gics_map(timeout: int = 25) -> Dict[str, GicsClassification]:
    """
    Fetch NASDAQ Official Stock Screener bulk JSON (~7,000 NYSE/NASDAQ/AMEX stocks & ADRs)
    in a single free request and normalize every ticker into official MSCI GICS®.
    """
    global _NASDAQ_GICS_CACHE
    if _NASDAQ_GICS_CACHE is not None:
        return _NASDAQ_GICS_CACHE

    with _NASDAQ_GICS_LOCK:
        if _NASDAQ_GICS_CACHE is not None:
            return _NASDAQ_GICS_CACHE

        mapping: Dict[str, GicsClassification] = {}
        try:
            url = "https://api.nasdaq.com/api/screener/stocks?tableonly=true&limit=25000&download=true"
            headers = {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
                ),
                "Accept": "application/json, text/plain, */*",
                "Origin": "https://www.nasdaq.com",
                "Referer": "https://www.nasdaq.com/",
            }
            resp = requests.get(url, headers=headers, timeout=timeout)
            resp.raise_for_status()
            rows = (resp.json().get("data") or {}).get("rows") or []
            for row in rows:
                sym = str(row.get("symbol", "")).strip().upper()
                sec = str(row.get("sector", "") or "").strip()
                ind = str(row.get("industry", "") or "").strip()
                if not sym or (not sec and not ind):
                    continue
                gics = map_text_to_gics(sec, ind, source="msci_gics_nasdaq")
                if gics.is_known:
                    mapping[sym] = gics
                    if "/" in sym:
                        mapping.setdefault(sym.replace("/", "-"), gics)
                    if "." in sym:
                        mapping.setdefault(sym.replace(".", "-"), gics)
            if mapping:
                print(f"[INFO] Loaded NASDAQ -> MSCI GICS bulk table: {len(mapping):,} symbols.")
        except Exception as exc:
            print(f"[WARN] NASDAQ -> MSCI GICS bulk load failed: {exc}", file=sys.stderr)

        _NASDAQ_GICS_CACHE = mapping
        return _NASDAQ_GICS_CACHE


def resolve_gics_classification(
    ticker: str,
    raw_sector: str = "",
    raw_industry: str = "",
    allow_network: bool = True,
) -> GicsClassification:
    """
    Resolve `ticker` into official MSCI GICS® (Sector, Industry Group, Sub-Industry, 8-digit code):
      1. Official S&P Composite 1500 GICS directory (exact MSCI/S&P assignment)
      2. Provided Yahoo/fundamental sector & industry mapped into MSCI GICS®
      3. NASDAQ Official Bulk Screener mapped into MSCI GICS® (zero per-ticker throttling)
    """
    sym = ticker.strip().upper()
    alt_dot = sym.replace("-", ".")
    alt_dash = sym.replace(".", "-")

    # 1. Exact official S&P 1500 GICS assignment first
    if allow_network:
        sp_map = _get_sp1500_gics_map()
        hit = sp_map.get(sym) or sp_map.get(alt_dot) or sp_map.get(alt_dash)
        if hit and hit.is_known:
            return hit

    # 2. Normalize Yahoo / existing provider labels into official MSCI GICS
    if (raw_industry and raw_industry != "Unknown") or (raw_sector and raw_sector != "Unknown"):
        mapped = map_text_to_gics(raw_sector, raw_industry, source="msci_gics_yahoo")
        if mapped.is_known:
            return mapped

    # 3. Bulk NASDAQ Screener -> official MSCI GICS (covers all non-S&P 1500 & ADRs)
    if allow_network:
        nq_map = _get_nasdaq_gics_map()
        hit = nq_map.get(sym) or nq_map.get(alt_dot) or nq_map.get(alt_dash)
        if hit and hit.is_known:
            return hit

    return GicsClassification("Unknown", "Unknown", "Unknown", "", "", "", "none")
