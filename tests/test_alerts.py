"""Tests for alert rules."""


from template_mlops_infrastructure.monitoring.alerts import (
    AlertManager,
    AlertSeverity,
    AlertStatus,
    AnomalyRule,
    ThresholdRule,
    TrendRule,
)


class TestThresholdRule:
    def test_gt_trigger(self):
        rule = ThresholdRule("cpu_high", "cpu", 90.0, comparison="gt")
        alert = rule.evaluate(95.0)
        assert alert is not None
        assert alert.status == AlertStatus.FIRING
        assert alert.severity == AlertSeverity.WARNING

    def test_gt_no_trigger(self):
        rule = ThresholdRule("cpu_high", "cpu", 90.0, comparison="gt")
        alert = rule.evaluate(85.0)
        assert alert is None

    def test_lt_trigger(self):
        rule = ThresholdRule("disk_low", "disk", 10.0, comparison="lt")
        alert = rule.evaluate(5.0)
        assert alert is not None

    def test_gte_boundary(self):
        rule = ThresholdRule("mem_high", "memory", 80.0, comparison="gte")
        alert = rule.evaluate(80.0)
        assert alert is not None

    def test_custom_severity(self):
        rule = ThresholdRule("critical_cpu", "cpu", 95.0, severity=AlertSeverity.CRITICAL)
        alert = rule.evaluate(96.0)
        assert alert is not None
        assert alert.severity == AlertSeverity.CRITICAL


class TestTrendRule:
    def test_increasing_trend(self):
        rule = TrendRule("latency_trend", "latency", periods=3, direction="increasing")
        alert = rule.evaluate([1.0, 2.0, 3.0, 4.0])
        assert alert is not None

    def test_no_trend(self):
        rule = TrendRule("latency_trend", "latency", periods=3, direction="increasing")
        alert = rule.evaluate([1.0, 3.0, 2.0, 4.0])
        assert alert is None

    def test_insufficient_data(self):
        rule = TrendRule("test", "metric", periods=5)
        alert = rule.evaluate([1.0, 2.0])
        assert alert is None

    def test_decreasing_trend(self):
        rule = TrendRule("throughput_drop", "throughput", periods=3, direction="decreasing")
        alert = rule.evaluate([10.0, 8.0, 5.0, 3.0])
        assert alert is not None


class TestAnomalyRule:
    def test_anomaly_detected(self):
        rule = AnomalyRule("cpu_anomaly", "cpu", z_threshold=2.0, min_samples=5)
        history = [50.0, 51.0, 49.0, 50.0, 52.0, 48.0, 51.0, 50.0, 49.0, 50.0]
        alert = rule.evaluate(100.0, history)
        assert alert is not None

    def test_no_anomaly(self):
        rule = AnomalyRule("cpu_anomaly", "cpu", z_threshold=3.0, min_samples=5)
        history = [50.0, 51.0, 49.0, 50.0, 52.0, 48.0]
        alert = rule.evaluate(51.0, history)
        assert alert is None

    def test_insufficient_history(self):
        rule = AnomalyRule("test", "metric", min_samples=10)
        alert = rule.evaluate(100.0, [1.0, 2.0])
        assert alert is None


class TestAlertManager:
    def test_evaluate_threshold(self):
        mgr = AlertManager()
        mgr.add_threshold_rule(ThresholdRule("cpu_high", "cpu", 90.0))
        alerts = mgr.evaluate_threshold("cpu", 95.0)
        assert len(alerts) == 1
        assert len(mgr.get_history()) == 1

    def test_evaluate_trend(self):
        mgr = AlertManager()
        mgr.add_trend_rule(TrendRule("lat_up", "latency", periods=3, direction="increasing"))
        alerts = mgr.evaluate_trend("latency", [1.0, 2.0, 3.0, 4.0])
        assert len(alerts) == 1

    def test_handler_called(self):
        mgr = AlertManager()
        mgr.add_threshold_rule(ThresholdRule("test", "metric", 50.0))
        received = []
        mgr.add_handler(lambda a: received.append(a))
        mgr.evaluate_threshold("metric", 60.0)
        assert len(received) == 1
        assert received[0].rule_name == "test"
