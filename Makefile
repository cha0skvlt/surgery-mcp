BIN := target/release/surgery-mcp

.PHONY: fmt lint test release smoke check

fmt:
	cargo fmt --check

lint:
	cargo clippy --all-targets -- -D warnings

# Unit tests: projection, direction, weight distribution, bf16/f32 roundtrip.
test:
	cargo test

release:
	cargo build --release
	@ls -lh $(BIN)

# End-to-end through the real binary: handshake, tool list, health.
smoke:
	cargo build --release
	@python3 scripts/smoke.py

check: fmt lint test
