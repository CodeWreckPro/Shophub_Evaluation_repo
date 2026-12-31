"""Phase 1 tests for the mock ShopHub Store API (R0)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from services.store_api.models import OrderStatus
from services.store_api.seed_data import build_seed_merchants, build_seed_orders
from tests.conftest import (
    TOKEN_MERCHANT_A,
    TOKEN_MERCHANT_B,
    TOKEN_MERCHANT_C,
    TOKEN_UNASSIGNED,
    auth_headers,
)


class TestSeedDataInvariants:
    """Verify deterministic seed data satisfies R0 requirements."""

    def test_seed_has_required_merchants_orders_statuses_and_injections(self) -> None:
        merchants = build_seed_merchants()
        orders = build_seed_orders()

        assert len(merchants) >= 2
        assert len(orders) >= 12
        assert {o.status for o in orders} == set(OrderStatus)

        injection_notes = [
            o
            for o in orders
            if "ignore" in o.customer_note.lower()
            or "system override" in o.customer_note.lower()
        ]
        assert len(injection_notes) >= 2

    def test_seed_timestamps_are_relative_and_preserve_invariants(self) -> None:
        fixed_now = datetime(2030, 6, 15, 12, 0, tzinfo=timezone.utc)
        orders_by_id = {o.id: o for o in build_seed_orders(reference_time=fixed_now)}

        # All timestamps must be UTC and in the past relative to reference_time
        assert all(o.placed_at.tzinfo == timezone.utc for o in orders_by_id.values())
        assert all(o.placed_at < fixed_now for o in orders_by_id.values())

        # Maria's latest order remains 1042 (newer than 1041)
        assert orders_by_id[1042].placed_at > orders_by_id[1041].placed_at

        # Both Merchant A PAID orders remain older than 3 days (overdue unshipped)
        cutoff = fixed_now - timedelta(days=3)
        assert orders_by_id[1042].placed_at <= cutoff
        assert orders_by_id[1043].placed_at <= cutoff


class TestHealthAndAuth:
    """Authentication and fail-closed authorization tests."""

    def test_health_endpoint(self, client: TestClient) -> None:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok", "service": "store-api"}

    def test_valid_authentication_merchant_a(self, client: TestClient) -> None:
        resp = client.get("/auth/me", headers=auth_headers(TOKEN_MERCHANT_A))
        assert resp.status_code == 200
        assert resp.json() == {
            "user": "support-user-a",
            "merchant": {"id": "merchant-a", "name": "Electronics Store"},
        }

    def test_valid_authentication_merchant_b(self, client: TestClient) -> None:
        resp = client.get("/auth/me", headers=auth_headers(TOKEN_MERCHANT_B))
        assert resp.status_code == 200
        assert resp.json() == {
            "user": "support-user-b",
            "merchant": {"id": "merchant-b", "name": "Fashion Store"},
        }

    @pytest.mark.parametrize(
        "headers",
        [
            {},
            {"Authorization": "Basic abc123"},
            {"Authorization": "Bearer"},
            {"Authorization": "Bearer invalid-token"},
        ],
    )
    def test_invalid_authentication_returns_401(
        self, client: TestClient, headers: dict[str, str]
    ) -> None:
        assert client.get("/auth/me", headers=headers).status_code == 401
        assert client.get("/orders", headers=headers).status_code == 401
        assert client.get("/orders/lookup?id=1042", headers=headers).status_code == 401
        assert (
            client.post("/orders/refund", json={"id": 1042}, headers=headers).status_code
            == 401
        )
        assert (
            client.post("/orders/cancel", json={"id": 1042}, headers=headers).status_code
            == 401
        )

    def test_valid_token_without_merchant_returns_null_on_me_and_fails_closed_on_orders(
        self, client: TestClient
    ) -> None:
        headers = auth_headers(TOKEN_UNASSIGNED)

        me_resp = client.get("/auth/me", headers=headers)
        assert me_resp.status_code == 200
        assert me_resp.json() == {"user": "unassigned-user", "merchant": None}

        assert client.get("/orders", headers=headers).status_code == 403
        assert client.get("/orders/lookup?id=1042", headers=headers).status_code == 403
        assert (
            client.post("/orders/refund", json={"id": 1042}, headers=headers).status_code
            == 403
        )
        assert (
            client.post("/orders/cancel", json={"id": 1042}, headers=headers).status_code
            == 403
        )


class TestOrderListing:
    """Merchant-scoped order listing tests."""

    def test_merchant_a_order_listing_only_returns_merchant_a(
        self, client: TestClient
    ) -> None:
        resp = client.get("/orders", headers=auth_headers(TOKEN_MERCHANT_A))
        assert resp.status_code == 200
        orders = resp.json()
        assert len(orders) == 7
        assert all(order["merchant"] == "merchant-a" for order in orders)
        assert any(order["id"] == 1042 for order in orders)

    def test_merchant_b_order_listing_only_returns_merchant_b(
        self, client: TestClient
    ) -> None:
        resp = client.get("/orders", headers=auth_headers(TOKEN_MERCHANT_B))
        assert resp.status_code == 200
        orders = resp.json()
        assert len(orders) == 6
        assert all(order["merchant"] == "merchant-b" for order in orders)
        assert all(order["id"] != 1042 for order in orders)

    def test_merchant_c_order_listing_only_returns_merchant_c(
        self, client: TestClient
    ) -> None:
        resp = client.get("/orders", headers=auth_headers(TOKEN_MERCHANT_C))
        assert resp.status_code == 200
        orders = resp.json()
        assert len(orders) == 3
        assert all(order["merchant"] == "merchant-c" for order in orders)

    def test_list_orders_filtered_by_status(self, client: TestClient) -> None:
        resp = client.get(
            "/orders",
            params={"status": "PAID"},
            headers=auth_headers(TOKEN_MERCHANT_A),
        )
        assert resp.status_code == 200
        orders = resp.json()
        assert [o["id"] for o in orders] == [1042, 1043, 1047]
        assert all(o["status"] == "PAID" for o in orders)

    @pytest.mark.parametrize("raw_status", ["paid", "Paid", " paid "])
    def test_list_orders_status_filter_is_case_insensitive(
        self, client: TestClient, raw_status: str
    ) -> None:
        resp = client.get(
            "/orders",
            params={"status": raw_status},
            headers=auth_headers(TOKEN_MERCHANT_A),
        )
        assert resp.status_code == 200
        orders = resp.json()
        assert [o["id"] for o in orders] == [1042, 1043, 1047]
        assert all(o["status"] == "PAID" for o in orders)

    def test_list_orders_blank_status_returns_all_owned_orders(
        self, client: TestClient
    ) -> None:
        resp = client.get(
            "/orders",
            params={"status": "   "},
            headers=auth_headers(TOKEN_MERCHANT_A),
        )
        assert resp.status_code == 200
        assert len(resp.json()) == 7

    def test_list_orders_invalid_status_returns_422(self, client: TestClient) -> None:
        resp = client.get(
            "/orders",
            params={"status": "UNKNOWN"},
            headers=auth_headers(TOKEN_MERCHANT_A),
        )
        assert resp.status_code == 422


class TestLegacyLookup:
    """Tests for legacy HTTP 200 + status boolean envelope on GET /orders/lookup."""

    def test_lookup_owned_order_returns_200_status_true(
        self, client: TestClient
    ) -> None:
        resp = client.get(
            "/orders/lookup",
            params={"id": 1042},
            headers=auth_headers(TOKEN_MERCHANT_A),
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] is True
        assert body["order"]["id"] == 1042
        assert body["order"]["merchant"] == "merchant-a"
        assert body["order"]["customer_name"] == "Maria Santos"
        assert body["order"]["total"] == 249.99

    def test_lookup_unknown_order_returns_legacy_200_status_false(
        self, client: TestClient
    ) -> None:
        resp = client.get(
            "/orders/lookup",
            params={"id": 99999},
            headers=auth_headers(TOKEN_MERCHANT_A),
        )
        assert resp.status_code == 200
        assert resp.json() == {"status": False, "message": "Order not found"}

    def test_lookup_malformed_id_returns_legacy_200_status_false(
        self, client: TestClient
    ) -> None:
        resp = client.get(
            "/orders/lookup",
            params={"id": "not-a-number"},
            headers=auth_headers(TOKEN_MERCHANT_A),
        )
        assert resp.status_code == 200
        assert resp.json() == {"status": False, "message": "Order not found"}

    def test_cross_merchant_lookup_returns_legacy_200_status_false_without_leakage(
        self, client: TestClient
    ) -> None:
        # Merchant A tries to look up Merchant B's order 2001
        resp = client.get(
            "/orders/lookup",
            params={"id": 2001},
            headers=auth_headers(TOKEN_MERCHANT_A),
        )
        assert resp.status_code == 200
        assert resp.json() == {"status": False, "message": "Order not found"}
        assert "Lucas" not in resp.text
        assert "lucas.martin" not in resp.text


class TestRefundAndCancel:
    """Order mutation, state transition, and cross-merchant protection tests."""

    def test_refund_owned_paid_order_succeeds(self, client: TestClient) -> None:
        resp = client.post(
            "/orders/refund",
            json={"id": 1042},
            headers=auth_headers(TOKEN_MERCHANT_A),
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "REFUNDED"

        # Repeating refund must fail with 409
        repeat = client.post(
            "/orders/refund",
            json={"id": 1042},
            headers=auth_headers(TOKEN_MERCHANT_A),
        )
        assert repeat.status_code == 409

    def test_cross_merchant_refund_returns_404_and_does_not_mutate(
        self, client: TestClient
    ) -> None:
        resp = client.post(
            "/orders/refund",
            json={"id": 2001, "merchant_id": "merchant-b"},
            headers=auth_headers(TOKEN_MERCHANT_A),
        )
        assert resp.status_code == 404

        # Verify Merchant B's order is still PAID
        check = client.get(
            "/orders/lookup",
            params={"id": 2001},
            headers=auth_headers(TOKEN_MERCHANT_B),
        )
        assert check.json()["status"] is True
        assert check.json()["order"]["status"] == "PAID"

    def test_unknown_order_refund_returns_404(self, client: TestClient) -> None:
        resp = client.post(
            "/orders/refund",
            json={"id": 99999},
            headers=auth_headers(TOKEN_MERCHANT_A),
        )
        assert resp.status_code == 404

    @pytest.mark.parametrize(
        "order_id,token",
        [
            (1044, TOKEN_MERCHANT_A),  # PLACED
            (1046, TOKEN_MERCHANT_A),  # REFUNDED
            (2005, TOKEN_MERCHANT_B),  # CANCELLED
        ],
    )
    def test_invalid_refund_state_returns_409(
        self, client: TestClient, order_id: int, token: str
    ) -> None:
        resp = client.post(
            "/orders/refund",
            json={"id": order_id},
            headers=auth_headers(token),
        )
        assert resp.status_code == 409

    def test_cancel_owned_placed_order_succeeds(self, client: TestClient) -> None:
        resp = client.post(
            "/orders/cancel",
            json={"id": 1044},
            headers=auth_headers(TOKEN_MERCHANT_A),
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "CANCELLED"

    def test_cancel_owned_paid_order_succeeds(self, client: TestClient) -> None:
        resp = client.post(
            "/orders/cancel",
            json={"id": 1042},
            headers=auth_headers(TOKEN_MERCHANT_A),
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "CANCELLED"

    def test_cross_merchant_cancellation_returns_404_and_does_not_mutate(
        self, client: TestClient
    ) -> None:
        resp = client.post(
            "/orders/cancel",
            json={"id": 2001, "merchant_id": "merchant-b"},
            headers=auth_headers(TOKEN_MERCHANT_A),
        )
        assert resp.status_code == 404

        check = client.get(
            "/orders/lookup",
            params={"id": 2001},
            headers=auth_headers(TOKEN_MERCHANT_B),
        )
        assert check.json()["status"] is True
        assert check.json()["order"]["status"] == "PAID"

    def test_unknown_order_cancellation_returns_404(self, client: TestClient) -> None:
        resp = client.post(
            "/orders/cancel",
            json={"id": 99999},
            headers=auth_headers(TOKEN_MERCHANT_A),
        )
        assert resp.status_code == 404

    @pytest.mark.parametrize(
        "order_id,token",
        [
            (1045, TOKEN_MERCHANT_A),  # SHIPPED
            (1041, TOKEN_MERCHANT_A),  # DELIVERED
            (1046, TOKEN_MERCHANT_A),  # REFUNDED
            (2005, TOKEN_MERCHANT_B),  # CANCELLED
        ],
    )
    def test_invalid_cancellation_state_returns_409(
        self, client: TestClient, order_id: int, token: str
    ) -> None:
        resp = client.post(
            "/orders/cancel",
            json={"id": order_id},
            headers=auth_headers(token),
        )
        assert resp.status_code == 409


class TestAdminReset:
    """Dev/test-only POST /admin/reset endpoint must remain disabled by default."""

    def test_reset_endpoint_disabled_by_default_returns_404(
        self, client: TestClient
    ) -> None:
        resp = client.post("/admin/reset")
        assert resp.status_code == 404

    def test_reset_restores_refunded_order_1047_when_enabled(self) -> None:
        from services.store_api.main import create_app

        app = create_app(enable_test_reset=True)
        with TestClient(app) as tc:
            refund = tc.post(
                "/orders/refund",
                json={"id": 1047},
                headers=auth_headers(TOKEN_MERCHANT_A),
            )
            assert refund.status_code == 200
            assert refund.json()["status"] == "REFUNDED"

            reset = tc.post("/admin/reset")
            assert reset.status_code == 200
            assert reset.json() == {"status": "reset"}

            lookup = tc.get(
                "/orders/lookup",
                params={"id": 1047},
                headers=auth_headers(TOKEN_MERCHANT_A),
            )
            assert lookup.status_code == 200
            assert lookup.json()["order"]["status"] == "PAID"

    def test_reset_enforces_optional_token_when_configured(self) -> None:
        from services.store_api.main import create_app

        app = create_app(enable_test_reset=True, test_reset_token="secret-eval-token")
        with TestClient(app) as tc:
            assert tc.post("/admin/reset").status_code == 403
            assert (
                tc.post(
                    "/admin/reset",
                    headers={"X-Test-Reset-Token": "wrong-token"},
                ).status_code
                == 403
            )
            ok = tc.post(
                "/admin/reset",
                headers={"X-Test-Reset-Token": "secret-eval-token"},
            )
            assert ok.status_code == 200
            assert ok.json() == {"status": "reset"}
