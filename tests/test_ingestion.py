"""Tests for stream producer drift injection and consumer normal buffering."""

from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from src.config import Settings
from src.ingestion.consumer import TransactionConsumer
from src.ingestion.producer import TransactionProducer
from src.schemas.transaction import TransactionPayload


def test_apply_drift_scales_amount_and_features() -> None:
    producer = TransactionProducer(Settings())
    payload = TransactionPayload(
        user_id="usr_drift_test",
        amount=100.0,
        latitude=40.0,
        longitude=-74.0,
        time_step=50.0,
        v1=2.0,
        v28=-1.0,
    )

    drifted = producer._apply_drift(payload)

    assert drifted.amount == 130.0
    assert drifted.v1 == 2.6
    assert drifted.v28 == -1.3
    assert drifted.time_step == payload.time_step
    assert drifted.transaction_id == payload.transaction_id


@pytest.mark.asyncio
async def test_consumer_buffers_only_below_threshold_transactions() -> None:
    predictor = MagicMock(is_ready=True, threshold=2.0)
    predictor.score_features.side_effect = [
        np.array([0.8]),  # below threshold -> buffered
        np.array([5.5]),  # above threshold -> excluded
    ]
    drift_monitor = MagicMock()
    consumer = TransactionConsumer(
        settings=Settings(),
        drift_monitor=drift_monitor,
        predictor=predictor,
    )
    consumer._send_to_dlq = AsyncMock()

    payload = TransactionPayload(
        user_id="usr_1",
        amount=42.0,
        currency="USD",
        latitude=40.7,
        longitude=-74.0,
        time_step=10.0,
    )
    raw_payload = {k.encode(): str(v).encode() for k, v in payload.to_redis_dict().items()}

    res1 = await consumer.process_message(b"1-0", raw_payload)
    res2 = await consumer.process_message(b"2-0", raw_payload)

    assert res1 is not None
    assert res2 is not None
    assert len(consumer.recent_normal_buffer) == 1

