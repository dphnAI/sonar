# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from unittest.mock import patch

import pytest

import sonar.envs as envs
from sonar.envs import (
    disable_envs_cache,
    enable_envs_cache,
    env_list_with_choices,
    env_set_with_choices,
    env_with_choices,
    environment_variables,
)
from sonar.exceptions import SonarValidationError


def test_getattr_without_cache(monkeypatch: pytest.MonkeyPatch):
    assert envs.SONAR_HOST_IP == ""
    assert envs.SONAR_PORT is None
    monkeypatch.setenv("SONAR_HOST_IP", "1.1.1.1")
    monkeypatch.setenv("SONAR_PORT", "1234")
    assert envs.SONAR_HOST_IP == "1.1.1.1"
    assert envs.SONAR_PORT == 1234
    # __getattr__ is not decorated with functools.cache
    assert not hasattr(envs.__getattr__, "cache_info")


def test_nixl_side_channel_host_is_not_compile_factor(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("SONAR_NIXL_SIDE_CHANNEL_HOST", "10.0.0.15")

    assert "SONAR_NIXL_SIDE_CHANNEL_HOST" not in envs.compile_factors()


def test_api_key_is_not_compile_factor(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SONAR_API_KEY", "sk-super-secret")

    assert "SONAR_API_KEY" not in envs.compile_factors()


def test_ray_bundle_indices_is_not_compile_factor(monkeypatch: pytest.MonkeyPatch):
    # Engines sharing a placement group get different bundle indices but
    # compile the same graphs, so they must share a cache key.
    monkeypatch.setenv("SONAR_RAY_BUNDLE_INDICES", "4,5,6,7")

    assert "SONAR_RAY_BUNDLE_INDICES" not in envs.compile_factors()


def test_chat_template_fuel_is_not_compile_factor(monkeypatch: pytest.MonkeyPatch):
    # Only bounds chat template rendering in the Rust frontend.
    monkeypatch.setenv("SONAR_CHAT_TEMPLATE_FUEL", "2000000")

    assert "SONAR_CHAT_TEMPLATE_FUEL" not in envs.compile_factors()


def test_frontend_and_install_envs_are_not_compile_factors(
    monkeypatch: pytest.MonkeyPatch,
):
    # Switching between the Python and Rust frontends, or between worktrees
    # with their own sonar-rs, must not invalidate the compile cache.
    frontend_envs = {
        "SONAR_USE_PRECOMPILED": "1",
        "SONAR_USE_PRECOMPILED_RUST": "1",
        "SONAR_SKIP_PRECOMPILED_VERSION_SUFFIX": "1",
        "SONAR_USE_RUST_FRONTEND": "1",
        "SONAR_USE_RUST_BENCH": "1",
        "SONAR_RUST_FRONTEND_PATH": "/opt/sonar-rs",
    }
    for name, value in frontend_envs.items():
        monkeypatch.setenv(name, value)

    assert frontend_envs.keys().isdisjoint(envs.compile_factors())


def test_p2p_side_channel_defaults_and_override(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("SONAR_P2P_SIDE_CHANNEL_HOST", raising=False)
    monkeypatch.delenv("SONAR_P2P_SIDE_CHANNEL_PORT", raising=False)
    assert envs.SONAR_P2P_SIDE_CHANNEL_HOST == "localhost"
    assert envs.SONAR_P2P_SIDE_CHANNEL_PORT == 5710

    monkeypatch.setenv("SONAR_P2P_SIDE_CHANNEL_HOST", "10.0.0.20")
    monkeypatch.setenv("SONAR_P2P_SIDE_CHANNEL_PORT", "5799")
    assert envs.SONAR_P2P_SIDE_CHANNEL_HOST == "10.0.0.20"
    assert envs.SONAR_P2P_SIDE_CHANNEL_PORT == 5799


def test_p2p_side_channel_envs_are_not_compile_factors(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("SONAR_P2P_SIDE_CHANNEL_HOST", "10.0.0.20")
    monkeypatch.setenv("SONAR_P2P_SIDE_CHANNEL_PORT", "5799")

    assert "SONAR_P2P_SIDE_CHANNEL_HOST" not in envs.compile_factors()
    assert "SONAR_P2P_SIDE_CHANNEL_PORT" not in envs.compile_factors()


def test_p2p_resource_limit_defaults_and_override(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("SONAR_P2P_MAX_PEERS", raising=False)
    monkeypatch.delenv("SONAR_P2P_HANDSHAKE_TIMEOUT_S", raising=False)
    monkeypatch.delenv("SONAR_P2P_IDLE_TIMEOUT_S", raising=False)
    assert envs.SONAR_P2P_MAX_PEERS == 128
    assert envs.SONAR_P2P_HANDSHAKE_TIMEOUT_S == 30
    assert envs.SONAR_P2P_IDLE_TIMEOUT_S == 300

    monkeypatch.setenv("SONAR_P2P_MAX_PEERS", "64")
    monkeypatch.setenv("SONAR_P2P_HANDSHAKE_TIMEOUT_S", "15")
    monkeypatch.setenv("SONAR_P2P_IDLE_TIMEOUT_S", "60")
    assert envs.SONAR_P2P_MAX_PEERS == 64
    assert envs.SONAR_P2P_HANDSHAKE_TIMEOUT_S == 15
    assert envs.SONAR_P2P_IDLE_TIMEOUT_S == 60


def test_pcie_transport_defaults_and_choices(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("SONAR_ALLREDUCE_PCIE_TRANSPORT", raising=False)
    assert envs.SONAR_ALLREDUCE_PCIE_TRANSPORT == "paired"

    monkeypatch.setenv("SONAR_ALLREDUCE_PCIE_TRANSPORT", "host")
    assert envs.SONAR_ALLREDUCE_PCIE_TRANSPORT == "host"

    monkeypatch.setenv("SONAR_ALLREDUCE_PCIE_TRANSPORT", "automatic")
    with pytest.raises(ValueError, match="SONAR_ALLREDUCE_PCIE_TRANSPORT"):
        _ = envs.SONAR_ALLREDUCE_PCIE_TRANSPORT


def test_getattr_with_cache(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SONAR_HOST_IP", "1.1.1.1")
    monkeypatch.setenv("SONAR_PORT", "1234")
    # __getattr__ is not decorated with functools.cache
    assert not hasattr(envs.__getattr__, "cache_info")

    # Enable envs cache and ignore ongoing environment changes
    enable_envs_cache()

    # __getattr__ is decorated with functools.cache
    assert hasattr(envs.__getattr__, "cache_info")
    start_hits = envs.__getattr__.cache_info().hits

    # 2 more hits due to SONAR_HOST_IP and SONAR_PORT accesses
    assert envs.SONAR_HOST_IP == "1.1.1.1"
    assert envs.SONAR_PORT == 1234
    assert envs.__getattr__.cache_info().hits == start_hits + 2

    # All environment variables are cached
    for environment_variable in environment_variables:
        envs.__getattr__(environment_variable)
    assert envs.__getattr__.cache_info().hits == start_hits + 2 + len(environment_variables)

    # Reset envs.__getattr__ back to none-cached version to
    # avoid affecting other tests
    envs.__getattr__ = envs.__getattr__.__wrapped__  # type: ignore[attr-defined]


def test_getattr_with_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SONAR_HOST_IP", "1.1.1.1")
    # __getattr__ is not decorated with functools.cache
    assert not hasattr(envs.__getattr__, "cache_info")

    # Enable envs cache and ignore ongoing environment changes
    enable_envs_cache()
    assert envs.SONAR_HOST_IP == "1.1.1.1"
    # With cache enabled, the environment variable value is cached and unchanged
    monkeypatch.setenv("SONAR_HOST_IP", "2.2.2.2")
    assert envs.SONAR_HOST_IP == "1.1.1.1"

    disable_envs_cache()
    assert envs.SONAR_HOST_IP == "2.2.2.2"
    # After cache disabled, the environment variable value would be synced
    # with os.environ
    monkeypatch.setenv("SONAR_HOST_IP", "3.3.3.3")
    assert envs.SONAR_HOST_IP == "3.3.3.3"


def test_is_envs_cache_enabled() -> None:
    assert not envs._is_envs_cache_enabled()
    enable_envs_cache()
    assert envs._is_envs_cache_enabled()

    # Only wrap one-layer of cache, so we only need to
    # call disable once to reset.
    enable_envs_cache()
    enable_envs_cache()
    enable_envs_cache()
    disable_envs_cache()
    assert not envs._is_envs_cache_enabled()

    disable_envs_cache()
    assert not envs._is_envs_cache_enabled()


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, None), ("0", False), ("1", True), ("auto", None), (" AUTO ", None)],
)
def test_use_rust_frontend(value: str | None, expected: bool | None) -> None:
    env = {} if value is None else {"SONAR_USE_RUST_FRONTEND": value}
    with patch.dict(os.environ, env, clear=True):
        assert environment_variables["SONAR_USE_RUST_FRONTEND"]() is expected


@pytest.mark.parametrize(
    "env",
    [
        {"SONAR_USE_RUST_FRONTEND": "1"},
        {"SONAR_USE_RUST_FRONTEND": "auto"},
        {"SONAR_USE_RUST_BENCH": "1"},
    ],
)
def test_rust_path_missing_is_none(env: dict[str, str]) -> None:
    """`enable_envs_cache` reads the path in every process, so a missing binary
    is left to the consumers that need it."""
    with (
        patch.dict(os.environ, env, clear=True),
        patch("sonar.envs.os.path.isfile", return_value=False),
    ):
        assert environment_variables["SONAR_RUST_FRONTEND_PATH"]() is None


class TestEnvWithChoices:
    """Test cases for env_with_choices function."""

    def test_default_value_returned_when_env_not_set(self):
        """Test default is returned when env var is not set."""
        env_func = env_with_choices("NONEXISTENT_ENV", "default", ["option1", "option2"])
        assert env_func() == "default"

    def test_none_default_returned_when_env_not_set(self):
        """Test that None is returned when env not set and default is None."""
        env_func = env_with_choices("NONEXISTENT_ENV", None, ["option1", "option2"])
        assert env_func() is None

    def test_valid_value_returned_case_sensitive(self):
        """Test that valid value is returned in case sensitive mode."""
        with patch.dict(os.environ, {"TEST_ENV": "option1"}):
            env_func = env_with_choices("TEST_ENV", "default", ["option1", "option2"], case_sensitive=True)
            assert env_func() == "option1"

    def test_valid_lowercase_value_returned_case_insensitive(self):
        """Test that lowercase value is accepted in case insensitive mode."""
        with patch.dict(os.environ, {"TEST_ENV": "option1"}):
            env_func = env_with_choices("TEST_ENV", "default", ["OPTION1", "OPTION2"], case_sensitive=False)
            assert env_func() == "option1"

    def test_valid_uppercase_value_returned_case_insensitive(self):
        """Test that uppercase value is accepted in case insensitive mode."""
        with patch.dict(os.environ, {"TEST_ENV": "OPTION1"}):
            env_func = env_with_choices("TEST_ENV", "default", ["option1", "option2"], case_sensitive=False)
            assert env_func() == "OPTION1"

    def test_invalid_value_raises_error_case_sensitive(self):
        """Test that invalid value raises ValueError in case sensitive mode."""
        with patch.dict(os.environ, {"TEST_ENV": "invalid"}):
            env_func = env_with_choices("TEST_ENV", "default", ["option1", "option2"], case_sensitive=True)
            with pytest.raises(ValueError, match="Invalid value 'invalid' for TEST_ENV"):
                env_func()

    def test_case_mismatch_raises_error_case_sensitive(self):
        """Test that case mismatch raises ValueError in case sensitive mode."""
        with patch.dict(os.environ, {"TEST_ENV": "OPTION1"}):
            env_func = env_with_choices("TEST_ENV", "default", ["option1", "option2"], case_sensitive=True)
            with pytest.raises(ValueError, match="Invalid value 'OPTION1' for TEST_ENV"):
                env_func()

    def test_invalid_value_raises_error_case_insensitive(self):
        """Test that invalid value raises ValueError when case insensitive."""
        with patch.dict(os.environ, {"TEST_ENV": "invalid"}):
            env_func = env_with_choices("TEST_ENV", "default", ["option1", "option2"], case_sensitive=False)
            with pytest.raises(ValueError, match="Invalid value 'invalid' for TEST_ENV"):
                env_func()

    def test_callable_choices_resolved_correctly(self):
        """Test that callable choices are resolved correctly."""

        def get_choices():
            return ["dynamic1", "dynamic2"]

        with patch.dict(os.environ, {"TEST_ENV": "dynamic1"}):
            env_func = env_with_choices("TEST_ENV", "default", get_choices)
            assert env_func() == "dynamic1"

    def test_callable_choices_with_invalid_value(self):
        """Test that callable choices raise error for invalid values."""

        def get_choices():
            return ["dynamic1", "dynamic2"]

        with patch.dict(os.environ, {"TEST_ENV": "invalid"}):
            env_func = env_with_choices("TEST_ENV", "default", get_choices)
            with pytest.raises(ValueError, match="Invalid value 'invalid' for TEST_ENV"):
                env_func()


def test_gdn_decode_kernel_env(monkeypatch: pytest.MonkeyPatch):
    env_func = environment_variables["SONAR_GDN_DECODE_KERNEL"]
    monkeypatch.delenv("SONAR_GDN_DECODE_KERNEL", raising=False)
    assert env_func() == "cuda"

    for value in ("cuda", "triton"):
        monkeypatch.setenv("SONAR_GDN_DECODE_KERNEL", value)
        assert env_func() == value

    for value in ("fused", "invalid"):
        monkeypatch.setenv("SONAR_GDN_DECODE_KERNEL", value)
        with pytest.raises(ValueError, match="SONAR_GDN_DECODE_KERNEL"):
            env_func()


def test_rocm_vit_fp8_pad_head_dim_env(monkeypatch: pytest.MonkeyPatch):
    env_func = environment_variables["SONAR_ROCM_VIT_FP8_PAD_HEAD_DIM"]
    monkeypatch.delenv("SONAR_ROCM_VIT_FP8_PAD_HEAD_DIM", raising=False)
    assert env_func() == 16

    for value, expected in (("", 16), ("0", 16), ("16", 16), ("128", 128)):
        monkeypatch.setenv("SONAR_ROCM_VIT_FP8_PAD_HEAD_DIM", value)
        assert env_func() == expected

    for value in ("32", "100", "256", "-1", "abc"):
        monkeypatch.setenv("SONAR_ROCM_VIT_FP8_PAD_HEAD_DIM", value)
        with pytest.raises(ValueError, match="SONAR_ROCM_VIT_FP8_PAD_HEAD_DIM"):
            env_func()


class TestEnvListWithChoices:
    """Test cases for env_list_with_choices function."""

    def test_default_list_returned_when_env_not_set(self):
        """Test that default list is returned when env var is not set."""
        env_func = env_list_with_choices("NONEXISTENT_ENV", ["default1", "default2"], ["option1", "option2"])
        assert env_func() == ["default1", "default2"]

    def test_empty_default_list_returned_when_env_not_set(self):
        """Test that empty default list is returned when env not set."""
        env_func = env_list_with_choices("NONEXISTENT_ENV", [], ["option1", "option2"])
        assert env_func() == []

    def test_single_valid_value_parsed_correctly(self):
        """Test that single valid value is parsed correctly."""
        with patch.dict(os.environ, {"TEST_ENV": "option1"}):
            env_func = env_list_with_choices("TEST_ENV", [], ["option1", "option2"])
            assert env_func() == ["option1"]

    def test_multiple_valid_values_parsed_correctly(self):
        """Test that multiple valid values are parsed correctly."""
        with patch.dict(os.environ, {"TEST_ENV": "option1,option2"}):
            env_func = env_list_with_choices("TEST_ENV", [], ["option1", "option2"])
            assert env_func() == ["option1", "option2"]

    def test_values_with_whitespace_trimmed(self):
        """Test that values with whitespace are trimmed correctly."""
        with patch.dict(os.environ, {"TEST_ENV": " option1 , option2 "}):
            env_func = env_list_with_choices("TEST_ENV", [], ["option1", "option2"])
            assert env_func() == ["option1", "option2"]

    def test_empty_values_filtered_out(self):
        """Test that empty values are filtered out."""
        with patch.dict(os.environ, {"TEST_ENV": "option1,,option2,"}):
            env_func = env_list_with_choices("TEST_ENV", [], ["option1", "option2"])
            assert env_func() == ["option1", "option2"]

    def test_empty_string_returns_default(self):
        """Test that empty string returns default."""
        with patch.dict(os.environ, {"TEST_ENV": ""}):
            env_func = env_list_with_choices("TEST_ENV", ["default"], ["option1", "option2"])
            assert env_func() == ["default"]

    def test_only_commas_returns_default(self):
        """Test that string with only commas returns default."""
        with patch.dict(os.environ, {"TEST_ENV": ",,,"}):
            env_func = env_list_with_choices("TEST_ENV", ["default"], ["option1", "option2"])
            assert env_func() == ["default"]

    def test_case_sensitive_validation(self):
        """Test case sensitive validation."""
        with patch.dict(os.environ, {"TEST_ENV": "option1,OPTION2"}):
            env_func = env_list_with_choices("TEST_ENV", [], ["option1", "option2"], case_sensitive=True)
            with pytest.raises(ValueError, match="Invalid value 'OPTION2' in TEST_ENV"):
                env_func()

    def test_case_insensitive_validation(self):
        """Test case insensitive validation."""
        with patch.dict(os.environ, {"TEST_ENV": "OPTION1,option2"}):
            env_func = env_list_with_choices("TEST_ENV", [], ["option1", "option2"], case_sensitive=False)
            assert env_func() == ["OPTION1", "option2"]

    def test_invalid_value_in_list_raises_error(self):
        """Test that invalid value in list raises ValueError."""
        with patch.dict(os.environ, {"TEST_ENV": "option1,invalid,option2"}):
            env_func = env_list_with_choices("TEST_ENV", [], ["option1", "option2"])
            with pytest.raises(ValueError, match="Invalid value 'invalid' in TEST_ENV"):
                env_func()

    def test_callable_choices_resolved_correctly(self):
        """Test that callable choices are resolved correctly."""

        def get_choices():
            return ["dynamic1", "dynamic2"]

        with patch.dict(os.environ, {"TEST_ENV": "dynamic1,dynamic2"}):
            env_func = env_list_with_choices("TEST_ENV", [], get_choices)
            assert env_func() == ["dynamic1", "dynamic2"]

    def test_callable_choices_with_invalid_value(self):
        """Test that callable choices raise error for invalid values."""

        def get_choices():
            return ["dynamic1", "dynamic2"]

        with patch.dict(os.environ, {"TEST_ENV": "dynamic1,invalid"}):
            env_func = env_list_with_choices("TEST_ENV", [], get_choices)
            with pytest.raises(ValueError, match="Invalid value 'invalid' in TEST_ENV"):
                env_func()

    def test_duplicate_values_preserved(self):
        """Test that duplicate values in the list are preserved."""
        with patch.dict(os.environ, {"TEST_ENV": "option1,option1,option2"}):
            env_func = env_list_with_choices("TEST_ENV", [], ["option1", "option2"])
            assert env_func() == ["option1", "option1", "option2"]


class TestEnvSetWithChoices:
    """Test cases for env_set_with_choices function."""

    def test_default_list_returned_when_env_not_set(self):
        """Test that default list is returned when env var is not set."""
        env_func = env_set_with_choices("NONEXISTENT_ENV", ["default1", "default2"], ["option1", "option2"])
        assert env_func() == {"default1", "default2"}

    def test_empty_default_list_returned_when_env_not_set(self):
        """Test that empty default list is returned when env not set."""
        env_func = env_set_with_choices("NONEXISTENT_ENV", [], ["option1", "option2"])
        assert env_func() == set()

    def test_single_valid_value_parsed_correctly(self):
        """Test that single valid value is parsed correctly."""
        with patch.dict(os.environ, {"TEST_ENV": "option1"}):
            env_func = env_set_with_choices("TEST_ENV", [], ["option1", "option2"])
            assert env_func() == {"option1"}

    def test_multiple_valid_values_parsed_correctly(self):
        """Test that multiple valid values are parsed correctly."""
        with patch.dict(os.environ, {"TEST_ENV": "option1,option2"}):
            env_func = env_set_with_choices("TEST_ENV", [], ["option1", "option2"])
            assert env_func() == {"option1", "option2"}

    def test_values_with_whitespace_trimmed(self):
        """Test that values with whitespace are trimmed correctly."""
        with patch.dict(os.environ, {"TEST_ENV": " option1 , option2 "}):
            env_func = env_set_with_choices("TEST_ENV", [], ["option1", "option2"])
            assert env_func() == {"option1", "option2"}

    def test_empty_values_filtered_out(self):
        """Test that empty values are filtered out."""
        with patch.dict(os.environ, {"TEST_ENV": "option1,,option2,"}):
            env_func = env_set_with_choices("TEST_ENV", [], ["option1", "option2"])
            assert env_func() == {"option1", "option2"}

    def test_empty_string_returns_default(self):
        """Test that empty string returns default."""
        with patch.dict(os.environ, {"TEST_ENV": ""}):
            env_func = env_set_with_choices("TEST_ENV", ["default"], ["option1", "option2"])
            assert env_func() == {"default"}

    def test_only_commas_returns_default(self):
        """Test that string with only commas returns default."""
        with patch.dict(os.environ, {"TEST_ENV": ",,,"}):
            env_func = env_set_with_choices("TEST_ENV", ["default"], ["option1", "option2"])
            assert env_func() == {"default"}

    def test_case_sensitive_validation(self):
        """Test case sensitive validation."""
        with patch.dict(os.environ, {"TEST_ENV": "option1,OPTION2"}):
            env_func = env_set_with_choices("TEST_ENV", [], ["option1", "option2"], case_sensitive=True)
            with pytest.raises(ValueError, match="Invalid value 'OPTION2' in TEST_ENV"):
                env_func()

    def test_case_insensitive_validation(self):
        """Test case insensitive validation."""
        with patch.dict(os.environ, {"TEST_ENV": "OPTION1,option2"}):
            env_func = env_set_with_choices("TEST_ENV", [], ["option1", "option2"], case_sensitive=False)
            assert env_func() == {"OPTION1", "option2"}

    def test_invalid_value_in_list_raises_error(self):
        """Test that invalid value in list raises ValueError."""
        with patch.dict(os.environ, {"TEST_ENV": "option1,invalid,option2"}):
            env_func = env_set_with_choices("TEST_ENV", [], ["option1", "option2"])
            with pytest.raises(ValueError, match="Invalid value 'invalid' in TEST_ENV"):
                env_func()

    def test_callable_choices_resolved_correctly(self):
        """Test that callable choices are resolved correctly."""

        def get_choices():
            return ["dynamic1", "dynamic2"]

        with patch.dict(os.environ, {"TEST_ENV": "dynamic1,dynamic2"}):
            env_func = env_set_with_choices("TEST_ENV", [], get_choices)
            assert env_func() == {"dynamic1", "dynamic2"}

    def test_callable_choices_with_invalid_value(self):
        """Test that callable choices raise error for invalid values."""

        def get_choices():
            return ["dynamic1", "dynamic2"]

        with patch.dict(os.environ, {"TEST_ENV": "dynamic1,invalid"}):
            env_func = env_set_with_choices("TEST_ENV", [], get_choices)
            with pytest.raises(ValueError, match="Invalid value 'invalid' in TEST_ENV"):
                env_func()

    def test_duplicate_values_deduped(self):
        """Test that duplicate values in the list are deduped."""
        with patch.dict(os.environ, {"TEST_ENV": "option1,option1,option2"}):
            env_func = env_set_with_choices("TEST_ENV", [], ["option1", "option2"])
            assert env_func() == {"option1", "option2"}


class TestSonarConfigureLogging:
    """Test cases for SONAR_CONFIGURE_LOGGING environment variable."""

    def test_configure_logging_defaults_to_true(self):
        """Test that SONAR_CONFIGURE_LOGGING defaults to True when not set."""
        # Ensure the env var is not set
        with patch.dict(os.environ, {}, clear=False):
            if "SONAR_CONFIGURE_LOGGING" in os.environ:
                del os.environ["SONAR_CONFIGURE_LOGGING"]

            # Clear cache if it exists
            if hasattr(envs.__getattr__, "cache_clear"):
                envs.__getattr__.cache_clear()

            result = envs.SONAR_CONFIGURE_LOGGING
            assert result is True
            assert isinstance(result, bool)

    def test_configure_logging_with_zero_string(self):
        """Test that SONAR_CONFIGURE_LOGGING='0' evaluates to False."""
        with patch.dict(os.environ, {"SONAR_CONFIGURE_LOGGING": "0"}):
            # Clear cache if it exists
            if hasattr(envs.__getattr__, "cache_clear"):
                envs.__getattr__.cache_clear()

            result = envs.SONAR_CONFIGURE_LOGGING
            assert result is False
            assert isinstance(result, bool)

    def test_configure_logging_with_one_string(self):
        """Test that SONAR_CONFIGURE_LOGGING='1' evaluates to True."""
        with patch.dict(os.environ, {"SONAR_CONFIGURE_LOGGING": "1"}):
            # Clear cache if it exists
            if hasattr(envs.__getattr__, "cache_clear"):
                envs.__getattr__.cache_clear()

            result = envs.SONAR_CONFIGURE_LOGGING
            assert result is True
            assert isinstance(result, bool)

    def test_configure_logging_with_invalid_value_raises_error(self):
        """Test that invalid SONAR_CONFIGURE_LOGGING value raises ValueError."""
        with patch.dict(os.environ, {"SONAR_CONFIGURE_LOGGING": "invalid"}):
            # Clear cache if it exists
            if hasattr(envs.__getattr__, "cache_clear"):
                envs.__getattr__.cache_clear()

            with pytest.raises(ValueError, match="invalid literal for int"):
                _ = envs.SONAR_CONFIGURE_LOGGING


class TestSonarMaxNSequences:
    def test_default_value(self):
        """Test that SONAR_MAX_N_SEQUENCES defaults to 64."""
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SONAR_MAX_N_SEQUENCES", None)
            if hasattr(envs.__getattr__, "cache_clear"):
                envs.__getattr__.cache_clear()

            assert envs.SONAR_MAX_N_SEQUENCES == 16384

    def test_custom_value(self, monkeypatch: pytest.MonkeyPatch):
        """Test that SONAR_MAX_N_SEQUENCES can be overridden."""
        monkeypatch.setenv("SONAR_MAX_N_SEQUENCES", "128")
        if hasattr(envs.__getattr__, "cache_clear"):
            envs.__getattr__.cache_clear()

        assert envs.SONAR_MAX_N_SEQUENCES == 128

    def test_sampling_params_respects_limit(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Test that SamplingParams rejects n above the limit."""
        from sonar.sampling_params import SamplingParams

        monkeypatch.delenv("SONAR_MAX_N_SEQUENCES", raising=False)
        if hasattr(envs.__getattr__, "cache_clear"):
            envs.__getattr__.cache_clear()

        max_n = envs.SONAR_MAX_N_SEQUENCES
        SamplingParams(n=max_n)

        with pytest.raises(SonarValidationError):
            SamplingParams(n=max_n + 1)

    def test_sampling_params_respects_custom_limit(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Test that SamplingParams uses the overridden env var limit."""
        from sonar.sampling_params import SamplingParams

        monkeypatch.setenv("SONAR_MAX_N_SEQUENCES", "128")
        if hasattr(envs.__getattr__, "cache_clear"):
            envs.__getattr__.cache_clear()

        SamplingParams(n=128)

        with pytest.raises(SonarValidationError):
            SamplingParams(n=129)
