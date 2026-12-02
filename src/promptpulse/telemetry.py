"""OpenTelemetry setup: traces exported over OTLP (to Jaeger), metrics exposed for Prometheus.

Every instrument lives on one `Telemetry` object instead of the global providers, so tests can
build an isolated instance with an in-memory reader and span exporter.
"""

from __future__ import annotations

from collections.abc import Sequence

from opentelemetry.exporter.prometheus import PrometheusMetricReader
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import MetricReader
from opentelemetry.sdk.metrics.view import ExplicitBucketHistogramAggregation, View
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter
from prometheus_client import CollectorRegistry, generate_latest

from promptpulse import __version__

LATENCY_BUCKETS = (
    0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.25, 0.35, 0.5, 0.75,
    1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.5, 10.0, 15.0, 30.0, 60.0,
)  # fmt: skip
SCORE_BUCKETS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0)
SIMILARITY_BUCKETS = (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.88, 0.9, 0.92, 0.94, 0.96, 0.98, 1.0)


class Telemetry:
    def __init__(
        self,
        service_name: str = "promptpulse",
        otlp_endpoint: str | None = None,
        metric_readers: Sequence[MetricReader] = (),
        span_exporter: SpanExporter | None = None,
    ) -> None:
        resource = Resource.create({"service.name": service_name, "service.version": __version__})

        self.registry = CollectorRegistry()
        readers: list[MetricReader] = [PrometheusMetricReader(registry=self.registry)]
        readers.extend(metric_readers)
        views = [
            View(instrument_name="promptpulse.*duration",
                 aggregation=ExplicitBucketHistogramAggregation(LATENCY_BUCKETS)),
            View(instrument_name="promptpulse.time_to_first_token",
                 aggregation=ExplicitBucketHistogramAggregation(LATENCY_BUCKETS)),
            View(instrument_name="promptpulse.quality.score",
                 aggregation=ExplicitBucketHistogramAggregation(SCORE_BUCKETS)),
            View(instrument_name="promptpulse.cache.similarity",
                 aggregation=ExplicitBucketHistogramAggregation(SIMILARITY_BUCKETS)),
        ]  # fmt: skip
        self.meter_provider = MeterProvider(resource=resource, metric_readers=readers, views=views)

        self.tracer_provider = TracerProvider(resource=resource)
        if otlp_endpoint:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

            endpoint = otlp_endpoint.rstrip("/")
            if not endpoint.endswith("/v1/traces"):
                endpoint += "/v1/traces"
            self.tracer_provider.add_span_processor(
                BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint, timeout=5))
            )
        if span_exporter is not None:
            self.tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))
        self.tracer = self.tracer_provider.get_tracer("promptpulse", __version__)

        m = self.meter_provider.get_meter("promptpulse", __version__)
        self.requests = m.create_counter(
            "promptpulse.requests", unit="{request}", description="Proxied requests"
        )
        self.in_flight = m.create_up_down_counter(
            "promptpulse.requests.in_flight", unit="{request}", description="Requests in progress"
        )
        self.request_duration = m.create_histogram(
            "promptpulse.request.duration", unit="s", description="End-to-end proxy latency"
        )
        self.upstream_duration = m.create_histogram(
            "promptpulse.upstream.duration", unit="s", description="Upstream LLM call latency"
        )
        self.ttft = m.create_histogram(
            "promptpulse.time_to_first_token", unit="s", description="Streaming time to first token"
        )
        self.upstream_retries = m.create_counter(
            "promptpulse.upstream.retries", unit="{retry}", description="Upstream retry attempts"
        )
        self.tokens = m.create_counter(
            "promptpulse.tokens", unit="{token}", description="Tokens billed by the upstream"
        )
        self.cost = m.create_counter(
            "promptpulse.cost", unit="usd", description="Estimated upstream spend (USD)"
        )
        self.tokens_saved = m.create_counter(
            "promptpulse.cache.tokens_saved", unit="{token}", description="Tokens avoided by cache"
        )
        self.cost_saved = m.create_counter(
            "promptpulse.cache.cost_saved", unit="usd", description="Spend avoided by cache (USD)"
        )
        self.cache_lookups = m.create_counter(
            "promptpulse.cache.lookups", unit="{lookup}", description="Cache lookups by result"
        )
        self.cache_similarity = m.create_histogram(
            "promptpulse.cache.similarity", unit="1", description="Best semantic match similarity"
        )
        self.errors = m.create_counter(
            "promptpulse.errors", unit="{error}", description="Errors by type"
        )
        self.quality_score = m.create_histogram(
            "promptpulse.quality.score", unit="1", description="LLM-as-a-Judge scores (0-1)"
        )
        self.judge_evaluations = m.create_counter(
            "promptpulse.judge.evaluations",
            unit="{evaluation}",
            description="Judge runs by outcome",
        )
        self.judge_tokens = m.create_counter(
            "promptpulse.judge.tokens", unit="{token}", description="Tokens spent by the judge"
        )
        self.dropped = m.create_counter(
            "promptpulse.queue.dropped", unit="{item}", description="Background items dropped"
        )

    def prometheus_text(self) -> bytes:
        return generate_latest(self.registry)

    def shutdown(self) -> None:
        self.tracer_provider.shutdown()
        self.meter_provider.shutdown()
