from typing import Any, Dict, List, Optional
from qdata.catalog import CatalogManager
from qdata.universes import fetchers

INBUILT_UNIVERSES: Dict[str, Dict[str, Any]] = {
    "nifty50": {
        "name": "nifty50",
        "display_name": "NIFTY 50",
        "description": "NSE India Nifty 50 benchmark index",
        "source": "nse",
        "url": "https://archives.nseindia.com/content/indices/ind_nifty50list.csv",
    },
    "niftynext50": {
        "name": "niftynext50",
        "display_name": "NIFTY Next 50",
        "description": "NSE India Nifty Next 50 index",
        "source": "nse",
        "url": "https://archives.nseindia.com/content/indices/ind_niftynext50list.csv",
    },
    "nifty500": {
        "name": "nifty500",
        "display_name": "NIFTY 500",
        "description": "NSE India Nifty 500 broad market index",
        "source": "nse",
        "url": "https://archives.nseindia.com/content/indices/ind_nifty500list.csv",
    },
    "niftymidcap150": {
        "name": "niftymidcap150",
        "display_name": "NIFTY Midcap 150",
        "description": "NSE India Nifty Midcap 150 index",
        "source": "nse",
        "url": "https://archives.nseindia.com/content/indices/ind_niftymidcap150list.csv",
    },
    "niftybank": {
        "name": "niftybank",
        "display_name": "NIFTY Bank",
        "description": "NSE India Banking sector index",
        "source": "nse",
        "url": "https://archives.nseindia.com/content/indices/ind_niftybanklist.csv",
    },
}


def get_inbuilt_universe_def(name: str) -> Optional[Dict[str, Any]]:
    return INBUILT_UNIVERSES.get(name.strip().lower())


def update_inbuilt_universe(
    catalog: CatalogManager,
    name: str,
    force: bool = False,
) -> List[str]:
    """
    Fetch and update an inbuilt index constituent list into the catalog.
    Requires force=True to ensure deterministic, user-controlled updates.
    """
    uname = name.strip().lower()
    univ_def = get_inbuilt_universe_def(uname)
    if not univ_def:
        known = ", ".join(INBUILT_UNIVERSES.keys())
        raise ValueError(f"Unknown inbuilt universe '{name}'. Supported inbuilt universes: {known}")

    if not force:
        raise ValueError(
            f"Updating inbuilt universe '{uname}' requires --force flag to prevent unintended index drift."
        )

    url = univ_def["url"]
    source = univ_def["source"]
    symbols = fetchers.fetch_nse_index_csv(url)

    catalog.save_universe(
        universe_name=uname,
        symbols=symbols,
        universe_type="inbuilt",
        source=source,
    )
    return catalog.get_universe_symbols(uname)
