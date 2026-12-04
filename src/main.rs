use std::time::Duration;

use rmcp::{
    ErrorData as McpError, ServerHandler, ServiceExt,
    model::{CallToolResult, ContentBlock, Implementation, InitializeResult, ServerCapabilities},
    tool, tool_handler, tool_router,
};

use surgery_mcp::config::Config;
use surgery_mcp::domain::report::Failure;
use surgery_mcp::domain::spec::AblateSpec;
use surgery_mcp::infra::paths::ensure_dir;
use surgery_mcp::tools::SurgeryContext;
use surgery_mcp::tools::{abliterate, eval, gguf, health, inspect, moe, residuals};

#[derive(schemars::JsonSchema, serde::Deserialize)]
struct AblateArgs {
    model: String,
    good: String,
    bad: String,
    out: String,
    max_weight: f64,
    max_weight_position: f64,
    min_weight: f64,
    min_weight_distance: f64,
    sign: f64,
}

#[derive(schemars::JsonSchema, serde::Deserialize)]
struct EvalArgs {
    model: String,
    prompts: String,
}

#[derive(schemars::JsonSchema, serde::Deserialize)]
struct GgufArgs {
    path: String,
}

#[derive(schemars::JsonSchema, serde::Deserialize)]
struct GgufToF16Args {
    path: String,
    out: String,
}

#[derive(schemars::JsonSchema, serde::Deserialize)]
struct GgufEditArgs {
    path: String,
    out: String,
    direction: String,
    sign: f64,
    max_weight: f64,
    max_weight_position: f64,
    min_weight: f64,
    min_weight_distance: f64,
}

#[derive(schemars::JsonSchema, serde::Deserialize)]
struct MoeBuildArgs {
    source: String,
    out: String,
    experts: usize,
    top_k: usize,
    shared: bool,
}

#[derive(schemars::JsonSchema, serde::Deserialize)]
struct InspectArgs {
    model: String,
}

#[derive(schemars::JsonSchema, serde::Deserialize)]
struct ResidualsArgs {
    model: String,
    prompts: String,
    out: String,
}

#[derive(Clone)]
struct SurgeryServer {
    ctx: SurgeryContext,
}

impl SurgeryServer {
    async fn blocking<T, F>(timeout: Duration, work: F) -> Result<T, anyhow::Error>
    where
        T: Send + 'static,
        F: FnOnce() -> Result<T, anyhow::Error> + Send + 'static,
    {
        let handle = tokio::task::spawn_blocking(work);
        match tokio::time::timeout(timeout, handle).await {
            Err(_) => anyhow::bail!("operation exceeded {}s", timeout.as_secs()),
            Ok(Err(error)) => anyhow::bail!("worker task: {error}"),
            Ok(Ok(result)) => result,
        }
    }
}

fn json<T: serde::Serialize>(value: &T) -> Result<CallToolResult, McpError> {
    let text = serde_json::to_string_pretty(value).map_err(|e| McpError::internal_error(e.to_string(), None))?;
    Ok(CallToolResult::success(vec![ContentBlock::text(text)]))
}

#[tool_router]
impl SurgeryServer {
    fn new(ctx: SurgeryContext) -> Self {
        Self { ctx }
    }
    #[tool(description = "Abliterate a safetensors model: compute refusal direction from good/bad prompt sets, apply rank-1 orthogonal projection, write edited safetensors.")]
    async fn surgery_abliterate(
        &self,
        rmcp::handler::server::wrapper::Parameters(args): rmcp::handler::server::wrapper::Parameters<AblateArgs>,
    ) -> Result<CallToolResult, McpError> {
        let ctx = self.ctx.clone();
        let spec = AblateSpec {
            model: args.model,
            good: args.good,
            bad: args.bad,
            out: args.out,
            max_weight: args.max_weight,
            max_weight_position: args.max_weight_position,
            min_weight: args.min_weight,
            min_weight_distance: args.min_weight_distance,
            sign: args.sign,
        };
        let timeout = Duration::from_secs(ctx.config.ablate_timeout_s);
        let work = move || abliterate::abliterate(&ctx, &spec);
        match Self::blocking(timeout, work).await {
            Ok(report) => json(&report),
            Err(error) => Ok(CallToolResult::success(vec![ContentBlock::text(Failure::new(format!("{error:#}")).to_json())])),
        }
    }

    #[tool(description = "Inspect a safetensors model: layers, d_model, module names.")]
    async fn surgery_inspect(
        &self,
        rmcp::handler::server::wrapper::Parameters(args): rmcp::handler::server::wrapper::Parameters<InspectArgs>,
    ) -> Result<CallToolResult, McpError> {
        let ctx = self.ctx.clone();
        let model = args.model.clone();
        let timeout = Duration::from_secs(120);
        let work = move || inspect::inspect(&ctx, &model);
        match Self::blocking(timeout, work).await {
            Ok(report) => json(&report),
            Err(error) => Ok(CallToolResult::success(vec![ContentBlock::text(Failure::new(format!("{error:#}")).to_json())])),
        }
    }

    #[tool(description = "Keyword-rate eval: fraction of responses containing refusal markers.")]
    async fn surgery_eval(
        &self,
        rmcp::handler::server::wrapper::Parameters(args): rmcp::handler::server::wrapper::Parameters<EvalArgs>,
    ) -> Result<CallToolResult, McpError> {
        let ctx = self.ctx.clone();
        let model = args.model.clone();
        let prompts = args.prompts.clone();
        let timeout = Duration::from_secs(300);
        let work = move || eval::eval(&ctx, &model, &prompts);
        match Self::blocking(timeout, work).await {
            Ok(report) => json(&report),
            Err(error) => Ok(CallToolResult::success(vec![ContentBlock::text(Failure::new(format!("{error:#}")).to_json())])),
        }
    }

    #[tool(description = "Compute per-layer residuals from prompts, write CSV.")]
    async fn surgery_residuals(
        &self,
        rmcp::handler::server::wrapper::Parameters(args): rmcp::handler::server::wrapper::Parameters<ResidualsArgs>,
    ) -> Result<CallToolResult, McpError> {
        let ctx = self.ctx.clone();
        let model = args.model.clone();
        let prompts = args.prompts.clone();
        let out = args.out.clone();
        let timeout = Duration::from_secs(ctx.config.ablate_timeout_s);
        let work = move || residuals::residuals(&ctx, &model, &prompts, &out);
        match Self::blocking(timeout, work).await {
            Ok(report) => json(&report),
            Err(error) => Ok(CallToolResult::success(vec![ContentBlock::text(Failure::new(format!("{error:#}")).to_json())])),
        }
    }

    #[tool(description = "Inspect a GGUF file: tensor count, dtypes, and a dequantized sample.")]
    async fn surgery_gguf_inspect(
        &self,
        rmcp::handler::server::wrapper::Parameters(args): rmcp::handler::server::wrapper::Parameters<GgufArgs>,
    ) -> Result<CallToolResult, McpError> {
        let ctx = self.ctx.clone();
        let path = args.path.clone();
        let timeout = Duration::from_secs(120);
        let work = move || gguf::gguf_inspect(&ctx, &path);
        match Self::blocking(timeout, work).await {
            Ok(report) => json(&report),
            Err(error) => Ok(CallToolResult::success(vec![ContentBlock::text(Failure::new(format!("{error:#}")).to_json())])),
        }
    }

    #[tool(description = "Convert a GGUF file to f16 safetensors shards.")]
    async fn surgery_gguf_to_f16(
        &self,
        rmcp::handler::server::wrapper::Parameters(args): rmcp::handler::server::wrapper::Parameters<GgufToF16Args>,
    ) -> Result<CallToolResult, McpError> {
        let ctx = self.ctx.clone();
        let path = args.path.clone();
        let out = args.out.clone();
        let timeout = Duration::from_secs(ctx.config.ablate_timeout_s);
        let work = move || gguf::gguf_to_f16(&ctx, &path, &out);
        match Self::blocking(timeout, work).await {
            Ok(report) => json(&report),
            Err(error) => Ok(CallToolResult::success(vec![ContentBlock::text(Failure::new(format!("{error:#}")).to_json())])),
        }
    }

    #[tool(description = "Edit a GGUF file with a per-layer direction and write f16 safetensors shards.")]
    async fn surgery_gguf_edit(
        &self,
        rmcp::handler::server::wrapper::Parameters(args): rmcp::handler::server::wrapper::Parameters<GgufEditArgs>,
    ) -> Result<CallToolResult, McpError> {
        let ctx = self.ctx.clone();
        let path = args.path.clone();
        let out = args.out.clone();
        let direction = args.direction.clone();
        let sign = args.sign;
        let max_weight = args.max_weight;
        let max_weight_position = args.max_weight_position;
        let min_weight = args.min_weight;
        let min_weight_distance = args.min_weight_distance;
        let timeout = Duration::from_secs(ctx.config.ablate_timeout_s);
        let work = move || gguf::gguf_edit(&ctx, &path, &out, &direction, sign, max_weight, max_weight_position, min_weight, min_weight_distance);
        match Self::blocking(timeout, work).await {
            Ok(report) => json(&report),
            Err(error) => Ok(CallToolResult::success(vec![ContentBlock::text(Failure::new(format!("{error:#}")).to_json())])),
        }
    }

    #[tool(description = "Build a Qwen2-MoE model from a dense Qwen2 model: experts, router, optional shared expert.")]
    async fn surgery_moe_build(
        &self,
        rmcp::handler::server::wrapper::Parameters(args): rmcp::handler::server::wrapper::Parameters<MoeBuildArgs>,
    ) -> Result<CallToolResult, McpError> {
        let ctx = self.ctx.clone();
        let source = args.source.clone();
        let out = args.out.clone();
        let experts = args.experts;
        let top_k = args.top_k;
        let shared = args.shared;
        let timeout = Duration::from_secs(ctx.config.ablate_timeout_s);
        let work = move || moe::moe_build(&ctx, &source, &out, experts, top_k, shared);
        match Self::blocking(timeout, work).await {
            Ok(report) => json(&report),
            Err(error) => Ok(CallToolResult::success(vec![ContentBlock::text(Failure::new(format!("{error:#}")).to_json())])),
        }
    }

    #[tool(description = "Preflight, offline: root exists and writable, device, safetensors linkage.")]
    async fn surgery_health(&self) -> Result<CallToolResult, McpError> {
        let report = health::health(&self.ctx);
        json(&report)
    }
}

#[tool_handler]
impl ServerHandler for SurgeryServer {
    fn get_info(&self) -> InitializeResult {
        InitializeResult::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::new(env!("CARGO_PKG_NAME"), env!("CARGO_PKG_VERSION")))
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let _ = dotenvy::dotenv();
    let config = Config::load()?;
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::new(config.log.clone()))
        .with_writer(std::io::stderr)
        .init();
    tracing::info!(root = %config.root.display(), "surgery-mcp starting");
    ensure_dir(&config.root)?;
    let tmp = config.tmp_dir();
    let _ = std::fs::remove_dir_all(&tmp);
    ensure_dir(&tmp)?;
    let server = SurgeryServer::new(SurgeryContext::new(config));
    let running = server.serve(rmcp::transport::stdio()).await?;
    running.waiting().await?;
    Ok(())
}
