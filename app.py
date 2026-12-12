"""Serve the IMOEX dashboard and its same-origin forecast API."""

import logging
import os
import sqlite3
from contextlib import asynccontextmanager, closing
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from math import ceil
from pathlib import Path
from threading import Event, Lock
from typing import Literal

import pandas as pd
import plotly
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, FiniteFloat, computed_field

from imoex import ROOT
from imoex.direction.service import DEFAULT as DIRECTION_ARTIFACTS
from imoex.market.iss import read_main_session_calendar
from imoex.service.forecast import (
    DEFAULT_DATABASE,
    MOSCOW,
    Forecast,
    PublicationStatus,
    active_version,
    dashboard_snapshot,
    initialize,
    load_release,
    publication_status,
    refresh_history,
    refresh_state,
    verify_release_reports,
)
from imoex.service.market import Market, market_snapshot
from imoex.service.storage import refresh_guard

UI = ROOT / "ui" / "dist"
PLOTLY = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
REFRESH_INTERVAL = timedelta(minutes=5)
MANUAL_REFRESH_INTERVAL = timedelta(seconds=15)
READINESS_TIMEOUT = 0.25
LOG = logging.getLogger(__name__)


class HistoryPoint(BaseModel):
    as_of_date: date
    target_end: date | None
    prediction_pct: FiniteFloat
    target_pct: FiniteFloat | None
    baseline_pct: FiniteFloat


class PublishedPoint(HistoryPoint):
    method: str | None = None
    model_version: str
    published_at_utc: datetime
    completed: int
    target_start: date | None = None

    @computed_field
    @property
    def evaluation_status(self) -> PublicationStatus:
        return publication_status(
            self.published_at_utc,
            self.target_start,
            completed=self.target_end is not None and self.target_pct is not None,
        )


class Metric(BaseModel):
    method: str
    rows: int
    mae_pp: FiniteFloat
    bias_pp: FiniteFloat


class DataStatus(BaseModel):
    status: Literal["iss", "cache", "snapshot"]
    latest_date: date | None
    updated_at: datetime | None


class DirectionThreshold(BaseModel):
    threshold_pct: FiniteFloat
    p_up_at_least_threshold: FiniteFloat | None
    p_down_at_least_threshold: FiniteFloat | None


class Direction(BaseModel):
    reference_up: FiniteFloat | None = None
    reference_down: FiniteFloat | None = None
    method: str | None = None
    as_of_date: date
    horizon: Literal[5]
    model_version: str
    p_up: FiniteFloat
    p_down: FiniteFloat
    p_flat: FiniteFloat
    thresholds: list[DirectionThreshold]


class DirectionPoint(Direction):
    target_start: date | None
    target_end: date | None
    actual_return_pct: FiniteFloat | None
    direction: Literal["up", "down", "flat"] | None


class DirectionPublication(DirectionPoint):
    published_at_utc: datetime
    evaluation_status: PublicationStatus
    completed: int


class DirectionData(BaseModel):
    direction: Direction | None = None
    direction_experimental: bool = False
    direction_history: list[DirectionPoint] = []
    direction_published: list[DirectionPublication] = []
    direction_status: Literal[
        "ready", "experimental", "insufficient_history", "unavailable"
    ] = "unavailable"


class Dashboard(DirectionData):
    forecast: Forecast | None
    data: DataStatus
    market: Market
    offline: bool
    problem: str | None
    refresh_in_progress: bool
    refresh_retry_after_seconds: int | None
    model_version: str
    method: str
    history: list[HistoryPoint]
    published: list[PublishedPoint]
    metrics: list[Metric]
    metrics_cohort: Literal["common_ohlc", "total"]


@lru_cache(maxsize=1)
def report(version: str):
    release = load_release(version=version)
    return release, *read_dashboard_reports(release.directory)


def read_dashboard_reports(directory: Path):
    history = pd.read_csv(directory / "test_predictions.csv")
    metrics = pd.read_csv(directory / "metrics.csv")
    cohort = "common_ohlc" if "common_ohlc" in metrics["slice"].values else "total"
    test_metrics = metrics.loc[
        (metrics["period"] == "test") & (metrics["slice"] == cohort)
    ].sort_values("mae_pp")
    if history.empty or test_metrics.empty:
        raise ValueError("Отчёт активной модели пуст")
    points = [HistoryPoint.model_validate(point) for point in records(history)]
    scores = [Metric.model_validate(metric) for metric in records(test_metrics)]
    return points, scores, cohort


def records(frame: pd.DataFrame) -> list[dict]:
    return frame.astype(object).where(frame.notna(), None).to_dict("records")


def utc_now() -> datetime:
    return datetime.now(UTC)


def remaining_delay(attempted_at: str | None, interval: timedelta) -> int | None:
    if attempted_at is None:
        return None
    wait = datetime.fromisoformat(attempted_at) + interval - utc_now()
    return max(0, ceil(wait.total_seconds())) or None


def _candidate_path(root: Path) -> Path | None:
    try:
        return root / active_version(root, pointer="candidate.json")
    except (OSError, ValueError, TypeError, KeyError):
        LOG.warning("Указатель экспериментальной модели недоступен")
        return None


def create_app(
    database: Path | None = None,
    *,
    offline: bool | None = None,
    demo_direction: Path | None = None,
    show_experiment: bool = True,
) -> FastAPI:
    if database is None:
        database = Path(os.getenv("IMOEX_DATABASE", str(DEFAULT_DATABASE)))
    if offline is None:
        offline = os.getenv("IMOEX_OFFLINE") == "1"

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        try:
            initialize(database)
            report(active_version())
        except (OSError, ValueError, TypeError, KeyError, sqlite3.Error):
            LOG.exception("Не удалось инициализировать сервис")
        yield

    api = FastAPI(title="IMOEX Volatility", lifespan=lifespan)
    update_lock = Lock()
    refresh_active = Event()

    def update_if_due(force: bool) -> tuple[str | None, bool]:
        if offline:
            return None, False
        if refresh_active.is_set():
            return None, True
        if not update_lock.acquire(blocking=False):
            return None, refresh_active.is_set()
        try:
            attempted_at = refresh_state(database).attempted_at
            interval = MANUAL_REFRESH_INTERVAL if force else REFRESH_INTERVAL
            if remaining_delay(attempted_at, interval) is None:
                refresh_active.set()
                with refresh_guard(database) as acquired:
                    if not acquired:
                        return None, True
                    refresh_history(database)
        except ValueError as error:
            LOG.warning("Проверка ISS пропущена: %s", error)
            return (
                "Не удалось проверить новые закрытия. Используются сохранённые данные.",
                False,
            )
        finally:
            refresh_active.clear()
            update_lock.release()
        return None, False

    def dashboard(*, force: bool = False) -> Dashboard:
        try:
            release, history, metrics, cohort = report(active_version())
            refresh_problem, skipped_active_refresh = update_if_due(force)
            preview = demo_direction
            if (
                preview is None
                and show_experiment
                and not (DIRECTION_ARTIFACTS / "active_model.json").exists()
            ):
                preview = _candidate_path(DIRECTION_ARTIFACTS)
            state, prediction, journal, forecast_problem, direction_data, prices = (
                dashboard_snapshot(
                    database,
                    release,
                    include_direction=True,
                    include_prices=True,
                    demo_direction=preview,
                )
            )
            refreshing = skipped_active_refresh or refresh_active.is_set()
            if state.status == "cache" and not refreshing:
                refresh_problem = "ISS временно недоступен. Используется последнее проверенное закрытие."
            published = records(journal.rename(columns={"actual_pct": "target_pct"}))
            try:
                extra = DirectionData.model_validate(direction_data)
            except ValueError:
                LOG.exception("Некорректный ответ модели направления")
                extra = DirectionData()
            return Dashboard(
                **extra.model_dump(),
                forecast=prediction,
                market=market_snapshot(
                    prices,
                    utc_now().astimezone(MOSCOW).date(),
                    read_main_session_calendar(),
                    history[0].as_of_date,
                ),
                data=DataStatus.model_validate(state, from_attributes=True),
                offline=offline,
                problem=forecast_problem or refresh_problem,
                refresh_in_progress=refreshing,
                refresh_retry_after_seconds=(
                    None
                    if offline
                    else remaining_delay(state.attempted_at, MANUAL_REFRESH_INTERVAL)
                ),
                model_version=release.version,
                method=release.metadata["method"],
                history=history,
                published=published,
                metrics=metrics,
                metrics_cohort=cohort,
            )
        except (OSError, ValueError, KeyError, sqlite3.Error) as error:
            LOG.exception("Не удалось подготовить прогноз")
            raise HTTPException(
                503, "Не удалось загрузить данные или модель."
            ) from error

    @api.get("/healthz")
    def health():
        return {"status": "ok"}

    @api.get("/readyz")
    def ready():
        try:
            database_uri = database.absolute().as_uri() + "?mode=ro"
            with closing(
                sqlite3.connect(database_uri, uri=True, timeout=READINESS_TIMEOUT)
            ) as db:
                db.execute("BEGIN")
                latest = db.execute(
                    """SELECT trade_date, board, session, source, open, high, low, close,
                        segment FROM daily_prices ORDER BY trade_date DESC LIMIT 1"""
                ).fetchone()
                if latest is None:
                    raise ValueError("В SQLite нет проверенных закрытий")
                date.fromisoformat(latest[0])
                db.execute(
                    """SELECT as_of_date, model_version, method, published_at_utc,
                        prediction_pct, baseline_pct, historical_percentile, completed,
                        target_start, target_end, actual_pct, source FROM forecasts LIMIT 0"""
                )
                db.execute(
                    "SELECT status, latest_date, updated_at, attempted_at FROM refresh_state WHERE id=1"
                )
                db.execute("SELECT last_date FROM snapshot_state WHERE id=1")
                db.execute(
                    "SELECT version, breaks, closed FROM calendar_state WHERE id=1"
                )
            release, _, _, _ = report(active_version())
            verify_release_reports(release.directory, release.metadata)
            if "format_version" not in release.metadata:
                read_dashboard_reports(release.directory)
        except (OSError, ValueError, TypeError, KeyError, sqlite3.Error) as error:
            LOG.warning("Сервис не готов: %s", error)
            return JSONResponse({"status": "unavailable"}, status_code=503)
        return JSONResponse({"status": "ready"})

    @api.get("/api/dashboard", response_model=Dashboard)
    def show_dashboard(response: Response):
        response.headers["Cache-Control"] = "no-store"
        return dashboard()

    @api.post("/api/refresh", response_model=Dashboard)
    def update_dashboard(response: Response):
        if offline:
            raise HTTPException(409, "Обновление отключено в автономном режиме.")
        response.headers["Cache-Control"] = "no-store"
        return dashboard(force=True)

    @api.get("/", include_in_schema=False)
    def index():
        return FileResponse(UI / "index.html", headers={"Cache-Control": "no-cache"})

    @api.get("/assets/plotly.js", include_in_schema=False)
    def chart_library():
        return FileResponse(PLOTLY, media_type="text/javascript")

    @api.get("/assets/source-sans-3.woff2", include_in_schema=False)
    def font():
        return FileResponse(
            ROOT / "static" / "source-sans-3.woff2", media_type="font/woff2"
        )

    api.mount("/assets", StaticFiles(directory=UI), name="assets")
    return api


app = create_app()


def _demo(offline: bool) -> FastAPI:
    work = ROOT / "runtime" / "direction-work"
    source = work if (work / "candidate.json").is_file() else DIRECTION_ARTIFACTS
    return create_app(
        work / ("demo.sqlite3" if offline else "live-demo.sqlite3"),
        offline=offline,
        demo_direction=_candidate_path(source),
        show_experiment=False,
    )


def create_demo() -> FastAPI:
    """Local demonstration on the fixed snapshot."""
    return _demo(offline=True)


def create_live_demo() -> FastAPI:
    """Local demonstration on ISS closes, separate from the public forecast log."""
    return _demo(offline=False)
