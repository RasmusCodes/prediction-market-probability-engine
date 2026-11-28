"""Registry of external datasets: where each comes from, what it is, and its terms.

Each entry is fetched through ``provenance.fetch`` so the stored copy carries URL, time and SHA-256.
"""
from __future__ import annotations

from .provenance import fetch

SOURCES = {
    "nber_cycles": {
        "url": "https://data.nber.org/data/cycles/business_cycle_dates.json",
        "source": "nber", "name": "business_cycle_dates.json",
        "description": "NBER US business cycle peaks and troughs (monthly)",
        "terms": "Public information published by the NBER Business Cycle Dating Committee",
    },
    "nyfed_yield_curve": {
        "url": "https://www.newyorkfed.org/medialibrary/media/research/capital_markets/allmonth.xls",
        "source": "nyfed", "name": "allmonth.xls",
        "description": "NY Fed yield-curve recession model data: 10-year and 3-month Treasury yields, spread, model "
                       "probability (monthly)",
        "terms": "Federal Reserve Bank of New York public research data",
    },
    "spf_anxious": {
        "url": "https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/survey-of-professional-"
               "forecasters/anxious-index/anxious_index_chart.xlsx",
        "source": "philadelphiafed", "name": "anxious_index_chart.xlsx",
        "description": "SPF anxious index: mean probability of a decline in real GDP in the following quarter",
        "terms": "Federal Reserve Bank of Philadelphia public survey data",
    },
    "spf_release_dates": {
        "url": "https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/survey-of-professional-"
               "forecasters/spf-release-dates.txt",
        "source": "philadelphiafed", "name": "spf-release-dates.txt",
        "description": "SPF survey deadlines and release dates",
        "terms": "Federal Reserve Bank of Philadelphia public survey data",
    },
    "sahm_realtime": {
        "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=SAHMREALTIME",
        "source": "fred", "name": "SAHMREALTIME.csv",
        "description": "Real-time Sahm rule recession indicator (monthly), computed by FRED from real-time vintages",
        "terms": "FRED; series by Claudia Sahm via FRED. Check FRED terms before redistributing",
    },
    "dol_claims": {
        "url": "https://oui.doleta.gov/unemploy/csv/ar539.csv",
        "source": "dol", "name": "ar539.csv",
        "description": "ETA 539 weekly unemployment insurance claims (not seasonally adjusted)",
        "terms": "US Department of Labor public data",
    },
    "cleveland_nowcast_month": {
        "url": "https://www.clevelandfed.org/-/media/files/webcharts/inflationnowcasting/nowcast_month.json",
        "source": "clevelandfed", "name": "nowcast_month.json",
        "description": "Cleveland Fed inflation nowcasts, month-over-month, daily paths per target month since 2013",
        "terms": "Federal Reserve Bank of Cleveland public research data",
    },
    "cleveland_nowcast_year": {
        "url": "https://www.clevelandfed.org/-/media/files/webcharts/inflationnowcasting/nowcast_year.json",
        "source": "clevelandfed", "name": "nowcast_year.json",
        "description": "Cleveland Fed inflation nowcasts, year-over-year",
        "terms": "Federal Reserve Bank of Cleveland public research data",
    },
    "gdpnow": {
        "url": "https://www.atlantafed.org/-/media/Project/Atlanta/FRBA/Documents/research-and-data/data/gdpnow/"
               "GDPTrackingModelDataAndForecasts.xlsx",
        "source": "atlantafed", "name": "GDPTrackingModelDataAndForecasts.xlsx",
        "description": "Atlanta Fed GDPNow model forecasts and history",
        "terms": "Federal Reserve Bank of Atlanta public research data",
    },
    "eia_gasoline": {
        "url": "https://www.eia.gov/dnav/pet/hist_xls/EMM_EPMR_PTE_NUS_DPGw.xls",
        "source": "eia", "name": "EMM_EPMR_PTE_NUS_DPGw.xls",
        "description": "US regular gasoline retail price, weekly",
        "terms": "US Energy Information Administration public data",
    },
}


def get(key: str, max_age_hours: float | None = None):
    s = SOURCES[key]
    return fetch(s["url"], s["source"], s["name"], terms=s["terms"], max_age_hours=max_age_hours)


def fetch_all(keys=None, max_age_hours: float | None = None) -> dict:
    out = {}
    for k in keys or SOURCES:
        try:
            out[k] = str(get(k, max_age_hours))
        except Exception as e:
            out[k] = f"ERROR {e}"
    return out
