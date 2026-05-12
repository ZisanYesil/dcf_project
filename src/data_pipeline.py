"""WRDS data pipeline for the AI-augmented DCF valuation project.

The pipeline builds a historical S&P 500 universe and saves raw extracts from:
- Compustat annual fundamentals
- CRSP monthly stock returns and market capitalization
- IBES 1-year-forward EPS and revenue consensus estimates
- Fama-French 3-factor monthly data

Run from the project root with:
    python -m src.data_pipeline
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
import wrds
from tqdm.auto import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
START_DATE = "2010-01-01"
END_DATE = "2023-12-31"

LOGGER = logging.getLogger(__name__)
KNOWN_DATE_COLUMNS = (
    "date",
    "datadate",
    "statpers",
    "fpedats",
    "per_end_date",
    "reference_period",
    "est_date",
    "anndats",
    "report_date",
    "pends",
    "public_date",
    "start_date",
    "end_date",
    "sp500_start",
    "sp500_end",
    "link_start",
    "link_end",
)


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration for the WRDS raw data extraction."""

    start_date: str = START_DATE
    end_date: str = END_DATE
    raw_dir: Path = RAW_DIR
    sp500_table: str = "crsp.msp500list"
    ccm_link_table: str = "crsp.ccmxpf_linktable"
    compustat_table: str = "comp.funda"
    crsp_monthly_table: str = "crsp.msf"
    crsp_names_table: str = "crsp.msenames"
    ibes_link_table: str = "wrdsapps.ibcrsphist"
    ff_table_candidates: tuple[str, ...] = ("ff.factors_monthly", "ff.factors_monthly_all")
    ibes_eps_table_candidates: tuple[str, ...] = ("ibes.statsum_epsus", "ibes.statsumu_epsus")
    ibes_sales_table_candidates: tuple[str, ...] = ("ibes.statsum_salesus", "ibes.statsumu_salesus")
    zacks_eps_consensus_table: str = "zacksamp.eps_cons_daily"
    zacks_sales_consensus_table: str = "zacksamp.sales_cons"
    zacks_surprise_table: str = "zacksamp.eps_surp"
    zacks_link_table: str = "zacksamp.samp_zids"
    finratio_table: str = "wrdsapps_finratio_ccm.firm_ratio_ccm"


class WRDSPipeline:
    """Extract raw WRDS data needed for DCF valuation research."""

    def __init__(self, config: PipelineConfig | None = None):
        self.config = config or PipelineConfig()
        self.config.raw_dir.mkdir(parents=True, exist_ok=True)
        self.db: wrds.Connection | None = None

    def __enter__(self) -> "WRDSPipeline":
        self.connect()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def connect(self) -> wrds.Connection:
        """Connect to WRDS using local WRDS credentials or interactive login."""
        if self.db is None:
            try:
                wrds_username = os.getenv("WRDS_USERNAME")
                self.db = wrds.Connection(wrds_username=wrds_username) if wrds_username else wrds.Connection()
                LOGGER.info("Connected to WRDS.")
            except Exception as exc:
                raise RuntimeError("Could not connect to WRDS. Check WRDS credentials and network access.") from exc
        return self.db

    def test_connection(self) -> list[str]:
        """Run a smoke test query and print available WRDS libraries."""
        db = self.connect()
        try:
            test_result = db.raw_sql("select 1 as connection_test")
            if test_result.empty or int(test_result.loc[0, "connection_test"]) != 1:
                raise RuntimeError("Unexpected result from SELECT 1.")

            libraries = db.list_libraries()
        except Exception as exc:
            raise RuntimeError("WRDS connection test failed.") from exc

        print("WRDS connection test passed.")
        print("Available WRDS libraries:")
        for library in libraries:
            print(f"- {library}")
        return libraries

    def close(self) -> None:
        """Close the WRDS connection."""
        if self.db is not None:
            self.db.close()
            self.db = None

    def run_all(self) -> dict[str, Path]:
        """Run the full raw extraction pipeline.

        Core WRDS datasets raise on failure. IBES and Zacks are optional because
        access varies by WRDS subscription and sample package availability.
        """
        outputs: dict[str, Path] = {}

        critical_tasks = [
            ("sp500_universe", self.pull_sp500_universe),
            ("compustat_fundamentals", self.pull_compustat_fundamentals),
            ("crsp_monthly", self.pull_crsp_monthly),
            ("fama_french_3factor", self.pull_fama_french_factors),
            ("firm_ratios", self.pull_finratios),
        ]
        optional_tasks = [
            ("ibes_consensus", self.pull_ibes_consensus),
            ("zacks_consensus", self.pull_zacks_consensus),
            ("zacks_surprise", self.pull_zacks_surprise),
        ]

        for name, task in tqdm(critical_tasks, desc="WRDS core datasets", unit="dataset"):
            try:
                outputs[name] = task()
            except Exception:
                LOGGER.exception("Failed while pulling %s.", name)
                raise

        for name, task in tqdm(optional_tasks, desc="WRDS optional datasets", unit="dataset"):
            try:
                outputs[name] = task()
            except Exception as exc:
                LOGGER.warning("Skipping optional dataset %s after failure: %s", name, exc, exc_info=True)

        return outputs

    def pull_sp500_universe(self) -> Path:
        """Pull historical S&P 500 constituents from CRSP."""
        query_factories = [
            (
                "start/ending",
                lambda: f"""
                    select distinct
                        permno,
                        start as start_date,
                        ending as end_date
                    from {self.config.sp500_table}
                    where start <= '{self.config.end_date}'
                      and coalesce(ending, '{self.config.end_date}') >= '{self.config.start_date}'
                """,
            ),
            (
                "begdt/enddt",
                lambda: f"""
                    select distinct
                        permno,
                        begdt as start_date,
                        enddt as end_date
                    from {self.config.sp500_table}
                    where begdt <= '{self.config.end_date}'
                      and coalesce(enddt, '{self.config.end_date}') >= '{self.config.start_date}'
                """,
            ),
        ]

        errors: list[str] = []
        for label, query_factory in query_factories:
            try:
                universe = self._read_sql(query_factory(), f"S&P 500 universe ({label})")
                break
            except Exception as exc:
                errors.append(f"{label}: {exc}")
                LOGGER.warning("Could not read S&P 500 universe with %s columns: %s", label, exc)
        else:
            joined_errors = "\n".join(errors)
            raise RuntimeError(f"Could not pull S&P 500 universe with known column layouts.\n{joined_errors}")

        return self._save_parquet(universe, "sp500_universe.parquet")

    def pull_compustat_fundamentals(self) -> Path:
        """Pull Compustat annual fundamentals for historical S&P 500 constituents."""
        query = f"""
            with sp500 as (
                select distinct
                    permno,
                    start as sp500_start,
                    coalesce(ending, '{self.config.end_date}') as sp500_end
                from {self.config.sp500_table}
                where start <= '{self.config.end_date}'
                  and coalesce(ending, '{self.config.end_date}') >= '{self.config.start_date}'
            ),
            links as (
                select distinct
                    s.permno,
                    l.gvkey
                from sp500 s
                join {self.config.ccm_link_table} l
                  on s.permno = l.lpermno
                 and l.linktype in ('LU', 'LC')
                 and l.linkprim in ('P', 'C')
                 and coalesce(l.linkdt, '{self.config.start_date}') <= s.sp500_end
                 and coalesce(l.linkenddt, '{self.config.end_date}') >= s.sp500_start
            )
            select distinct
                f.gvkey,
                l.permno,
                f.datadate,
                f.fyear,
                f.tic,
                f.conm,
                f.cusip,
                f.sale as revenue,
                f.ebit,
                f.dp as depreciation_amortization,
                f.capx as capex,
                f.wcap as working_capital,
                f.csho as shares_outstanding,
                f.at as total_assets,
                f.lt as total_liabilities,
                f.che as cash_and_equivalents,
                f.dlc as debt_current,
                f.dltt as debt_long_term
            from {self.config.compustat_table} f
            join links l
              on f.gvkey = l.gvkey
            where f.indfmt = 'INDL'
              and f.datafmt = 'STD'
              and f.popsrc = 'D'
              and f.consol = 'C'
              and f.fyear between 2010 and 2023
              and f.datadate between '{self.config.start_date}' and '{self.config.end_date}'
            order by f.gvkey, f.datadate
        """
        fundamentals = self._read_sql(query, "Compustat annual fundamentals")
        return self._save_parquet(fundamentals, "compustat_annual_fundamentals.parquet")

    def pull_crsp_monthly(self) -> Path:
        """Pull CRSP monthly returns and market capitalization for S&P 500 constituents."""
        query = f"""
            with sp500 as (
                select distinct
                    permno,
                    start as sp500_start,
                    coalesce(ending, '{self.config.end_date}') as sp500_end
                from {self.config.sp500_table}
                where start <= '{self.config.end_date}'
                  and coalesce(ending, '{self.config.end_date}') >= '{self.config.start_date}'
            )
            select
                m.permno,
                n.permco,
                n.ticker,
                n.comnam,
                m.date,
                m.ret,
                m.retx,
                m.prc,
                m.shrout,
                abs(m.prc) * m.shrout as market_cap
            from {self.config.crsp_monthly_table} m
            join sp500 s
              on m.permno = s.permno
             and m.date between s.sp500_start and s.sp500_end
            left join {self.config.crsp_names_table} n
              on m.permno = n.permno
             and m.date between n.namedt and n.nameendt
            where m.date between '{self.config.start_date}' and '{self.config.end_date}'
            order by m.permno, m.date
        """
        returns = self._read_sql(query, "CRSP monthly returns")
        return self._save_parquet(returns, "crsp_monthly_returns.parquet")

    def pull_ibes_consensus(self) -> Path:
        """Pull IBES 1-year-forward EPS and revenue consensus estimates."""
        eps = self._read_first_available(
            self.config.ibes_eps_table_candidates,
            self._ibes_eps_query(),
            "IBES EPS consensus",
        )
        sales = self._read_first_available(
            self.config.ibes_sales_table_candidates,
            self._ibes_sales_query(),
            "IBES revenue consensus",
        )

        consensus = pd.concat([eps.assign(measure="EPS"), sales.assign(measure="REVENUE")], ignore_index=True)
        return self._save_parquet(consensus, "ibes_consensus_1y_forward.parquet")

    def pull_fama_french_factors(self) -> Path:
        """Pull monthly Fama-French 3-factor data."""
        query_factory = lambda table: f"""
            select
                date,
                mktrf,
                smb,
                hml,
                rf
            from {table}
            where date between '{self.config.start_date}' and '{self.config.end_date}'
            order by date
        """
        factors = self._read_first_available(
            self.config.ff_table_candidates,
            query_factory,
            "Fama-French 3-factor data",
        )
        return self._save_parquet(factors, "fama_french_3factor_monthly.parquet")

    def pull_zacks_consensus(self) -> Path:
        """Pull Zacks EPS and sales consensus for S&P 500 constituents."""
        eps_query = f"""
            with sp500 as (
                select distinct
                    permno,
                    start as sp500_start,
                    coalesce(ending, '{self.config.end_date}') as sp500_end
                from {self.config.sp500_table}
                where start <= '{self.config.end_date}'
                  and coalesce(ending, '{self.config.end_date}') >= '{self.config.start_date}'
            ),
            zacks_links as (
                select distinct
                    s.permno,
                    z.zid,
                    z.zacks_id,
                    z.ticker,
                    z.hticker
                from sp500 s
                join {self.config.zacks_link_table} z
                  on s.permno = z.permno
            )
            select
                z.permno,
                z.zid,
                z.zacks_id,
                z.ticker as zacks_ticker,
                z.hticker,
                'EPS' as estimate_type,
                c.*
            from {self.config.zacks_eps_consensus_table} c
            join zacks_links z
              on c.zacks_id = z.zacks_id
            where c.reference_period between '{self.config.start_date}' and '{self.config.end_date}'
            order by z.permno, c.reference_period
        """
        sales_query = f"""
            with sp500 as (
                select distinct
                    permno,
                    start as sp500_start,
                    coalesce(ending, '{self.config.end_date}') as sp500_end
                from {self.config.sp500_table}
                where start <= '{self.config.end_date}'
                  and coalesce(ending, '{self.config.end_date}') >= '{self.config.start_date}'
            ),
            zacks_links as (
                select distinct
                    s.permno,
                    z.zid,
                    z.zacks_id,
                    z.ticker,
                    z.hticker
                from sp500 s
                join {self.config.zacks_link_table} z
                  on s.permno = z.permno
            )
            select
                z.permno,
                z.zid,
                z.zacks_id,
                z.ticker as zacks_ticker,
                z.hticker,
                'SALES' as estimate_type,
                c.*
            from {self.config.zacks_sales_consensus_table} c
            join zacks_links z
              on c.zacks_id = z.zacks_id
            where c.reference_period between '{self.config.start_date}' and '{self.config.end_date}'
            order by z.permno, c.reference_period
        """
        eps = self._read_sql(eps_query, "Zacks EPS consensus")
        sales = self._read_sql(sales_query, "Zacks sales consensus")
        consensus = pd.concat([eps, sales], ignore_index=True, sort=False)
        return self._save_parquet(consensus, "zacks_consensus.parquet")

    def pull_zacks_surprise(self) -> Path:
        """Pull Zacks EPS surprise data for S&P 500 constituents."""
        query = f"""
            with sp500 as (
                select distinct
                    permno,
                    start as sp500_start,
                    coalesce(ending, '{self.config.end_date}') as sp500_end
                from {self.config.sp500_table}
                where start <= '{self.config.end_date}'
                  and coalesce(ending, '{self.config.end_date}') >= '{self.config.start_date}'
            ),
            zacks_links as (
                select distinct
                    s.permno,
                    z.zid
                from sp500 s
                join {self.config.zacks_link_table} z
                  on s.permno = z.permno
            )
            select
                z.permno,
                s.*
            from {self.config.zacks_surprise_table} s
            join zacks_links z
              on s.zid = z.zid
            where s.report_date between '{self.config.start_date}' and '{self.config.end_date}'
            order by z.permno, s.report_date
        """
        surprise = self._read_sql(query, "Zacks EPS surprise")
        return self._save_parquet(surprise, "zacks_surprise.parquet")

    def pull_finratios(self) -> Path:
        """Pull WRDS financial ratios for S&P 500 constituents."""
        query = f"""
            with sp500 as (
                select distinct
                    permno,
                    start as sp500_start,
                    coalesce(ending, '{self.config.end_date}') as sp500_end
                from {self.config.sp500_table}
                where start <= '{self.config.end_date}'
                  and coalesce(ending, '{self.config.end_date}') >= '{self.config.start_date}'
            )
            select
                r.gvkey,
                r.permno,
                r.public_date,
                r.pe_exi,
                r.ptb,
                r.roe,
                r.roa,
                r.debt_at,
                r.curr_ratio,
                r.npm,
                r.at_turn,
                r.gpm,
                r.opmad,
                r.de_ratio,
                r.quick_ratio,
                r.mktcap,
                r.price,
                r.divyield,
                r.ffi48,
                r.ffi48_desc,
                r.gsector,
                r.gicdesc,
                r.ticker,
                r.cusip
            from {self.config.finratio_table} r
            join sp500 s
              on r.permno = s.permno
             and r.public_date between s.sp500_start and s.sp500_end
            where r.public_date between '{self.config.start_date}' and '{self.config.end_date}'
            order by r.permno, r.public_date
        """
        ratios = self._read_sql(query, "WRDS financial ratios")
        return self._save_parquet(ratios, "firm_ratios.parquet")

    def _ibes_eps_query(self):
        def query(table: str) -> str:
            return f"""
                with sp500 as (
                    select distinct
                        permno,
                        start as sp500_start,
                        coalesce(ending, '{self.config.end_date}') as sp500_end
                    from {self.config.sp500_table}
                    where start <= '{self.config.end_date}'
                      and coalesce(ending, '{self.config.end_date}') >= '{self.config.start_date}'
                ),
                ibes_links as (
                    select distinct
                        s.permno,
                        l.ticker as ibes_ticker,
                        greatest(coalesce(l.sdate, '{self.config.start_date}'), s.sp500_start) as link_start,
                        least(coalesce(l.edate, '{self.config.end_date}'), s.sp500_end) as link_end
                    from sp500 s
                    join {self.config.ibes_link_table} l
                      on s.permno = l.permno
                     and coalesce(l.sdate, '{self.config.start_date}') <= s.sp500_end
                     and coalesce(l.edate, '{self.config.end_date}') >= s.sp500_start
                )
                select
                    l.permno,
                    i.ticker as ibes_ticker,
                    i.cusip,
                    i.oftic,
                    i.cname,
                    i.statpers,
                    i.fpedats,
                    i.fpi,
                    i.numest,
                    i.meanest,
                    i.medest,
                    i.stdev,
                    i.highest,
                    i.lowest
                from {table} i
                join ibes_links l
                  on i.ticker = l.ibes_ticker
                 and i.statpers between l.link_start and l.link_end
                where i.statpers between '{self.config.start_date}' and '{self.config.end_date}'
                  and i.fpi = '1'
                order by l.permno, i.statpers
            """

        return query

    def _ibes_sales_query(self):
        def query(table: str) -> str:
            return f"""
                with sp500 as (
                    select distinct
                        permno,
                        start as sp500_start,
                        coalesce(ending, '{self.config.end_date}') as sp500_end
                    from {self.config.sp500_table}
                    where start <= '{self.config.end_date}'
                      and coalesce(ending, '{self.config.end_date}') >= '{self.config.start_date}'
                ),
                ibes_links as (
                    select distinct
                        s.permno,
                        l.ticker as ibes_ticker,
                        greatest(coalesce(l.sdate, '{self.config.start_date}'), s.sp500_start) as link_start,
                        least(coalesce(l.edate, '{self.config.end_date}'), s.sp500_end) as link_end
                    from sp500 s
                    join {self.config.ibes_link_table} l
                      on s.permno = l.permno
                     and coalesce(l.sdate, '{self.config.start_date}') <= s.sp500_end
                     and coalesce(l.edate, '{self.config.end_date}') >= s.sp500_start
                )
                select
                    l.permno,
                    i.ticker as ibes_ticker,
                    i.cusip,
                    i.oftic,
                    i.cname,
                    i.statpers,
                    i.fpedats,
                    i.fpi,
                    i.numest,
                    i.meanest,
                    i.medest,
                    i.stdev,
                    i.highest,
                    i.lowest,
                    i.curcode
                from {table} i
                join ibes_links l
                  on i.ticker = l.ibes_ticker
                 and i.statpers between l.link_start and l.link_end
                where i.statpers between '{self.config.start_date}' and '{self.config.end_date}'
                  and i.fpi = '1'
                order by l.permno, i.statpers
            """

        return query

    def _read_first_available(self, tables: Iterable[str], query_factory, label: str) -> pd.DataFrame:
        errors: list[str] = []
        for table in tqdm(list(tables), desc=f"{label} table fallback", unit="table", leave=False):
            try:
                LOGGER.info("Trying %s from %s.", label, table)
                return self._read_sql(query_factory(table), f"{label} ({table})")
            except Exception as exc:
                errors.append(f"{table}: {exc}")
                LOGGER.warning("Could not read %s from %s: %s", label, table, exc)

        joined_errors = "\n".join(errors)
        raise RuntimeError(f"No available WRDS table found for {label}.\n{joined_errors}")

    def _read_sql(self, query: str, label: str) -> pd.DataFrame:
        db = self.connect()
        try:
            with tqdm(total=1, desc=label, unit="query", leave=False) as progress:
                data = db.raw_sql(query)
                data = self._coerce_date_columns(data)
                progress.update(1)
        except Exception as exc:
            raise RuntimeError(f"WRDS query failed for {label}.") from exc

        if data.empty:
            LOGGER.warning("%s returned 0 rows.", label)
        else:
            LOGGER.info("%s returned %s rows and %s columns.", label, len(data), len(data.columns))
        return data

    def _save_parquet(self, data: pd.DataFrame, filename: str) -> Path:
        path = self.config.raw_dir / filename
        try:
            data.to_parquet(path, index=False)
        except Exception as exc:
            raise RuntimeError(
                f"Could not write {path}. Install pyarrow or fastparquet if parquet support is missing."
            ) from exc

        LOGGER.info("Saved %s rows to %s.", len(data), path)
        return path

    @staticmethod
    def _coerce_date_columns(data: pd.DataFrame) -> pd.DataFrame:
        for column in KNOWN_DATE_COLUMNS:
            if column in data.columns:
                data[column] = pd.to_datetime(data[column], errors="coerce")
        return data


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")
    with WRDSPipeline() as pipeline:
        outputs = pipeline.run_all()

    print("Saved raw WRDS extracts:")
    for name, path in outputs.items():
        print(f"- {name}: {path}")


if __name__ == "__main__":
    main()
