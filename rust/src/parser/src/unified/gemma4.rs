// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use serde_json::{Map, Number, Value};
use sonar_tokenizer::{DecodedText, DynTokenizer};
use winnow::ascii::multispace0 as ws0;
use winnow::combinator::{alt, delimited, eof, opt, separated, seq, terminated};
use winnow::error::{ContextError, ErrMode, ModalResult};
use winnow::prelude::*;
use winnow::stream::{Partial, Stream};
use winnow::token::{literal, take_till, take_until};
use xgrammar_structural_tag::format::{
    Format, JsonSchemaFormat, JsonSchemaStyle, TagFormat, TriggeredTagsFormat,
};
use xgrammar_structural_tag::tool::{BuilderToolChoice, FunctionToolParam};

use super::{
    Result, UnifiedParser, UnifiedParserContext, UnifiedParserError, UnifiedParserOutput, token_id,
};
use crate::output_grammar::{self, BuiltOutputGrammar, OutputGrammarContext, OutputGrammarError};
use crate::reasoning::last_reasoning_boundary;
use crate::schema::{JsonType, SchemaRoot};
use crate::tool::{JsonStyle, Tool, ToolCallDelta};
use crate::unified::parsing_failed;
use crate::utils::recursion::ParserRecursionGuard;
use crate::utils::{incomplete, parse_buffered_event, partial_prefix_len, safe_text_len_mul};

const REASONING_START: &str = "<|channel>thought\n";
const CHANNEL_START: &str = "<|channel>";
const CHANNEL_END: &str = "<channel|>";
const FRAMED_CHANNEL_END: &str = "\n<channel|>";
const TOOL_CALL_START: &str = "<|tool_call>";
const TOOL_CALL_END: &str = "<tool_call|>";
const CONTROL_MARKERS: [&str; 4] = [CHANNEL_START, CHANNEL_END, TOOL_CALL_START, TOOL_CALL_END];
const STRING_DELIM: &str = "<|\"|>";
const CALL_PREFIX: &str = "call:";
/// Bare header prefix some Gemma4 checkpoints emit instead of [`CALL_PREFIX`].
const BARE_CALL_PREFIX: &str = ":";

type Gemma4Input<'i> = Partial<&'i str>;

#[derive(Debug, Clone, PartialEq)]
enum Gemma4Event {
    Text,
    Reasoning,
    ReasoningStart,
    ReasoningEnd,
    ToolCallStart,
    ToolCallHeader {
        name: String,
        body: Gemma4CallBody,
    },
    ToolCall {
        args: Map<String, Value>,
    },
    /// A name-only call (`call:name<tool_call|>`) with no argument body.
    NameOnlyToolCall {
        name: String,
    },
}

/// Bracket pair around a Gemma4 call body, chosen by the opener after the name.
///
/// Gemma4 documents `call:name{...}`, but some checkpoints write
/// `call:name(...)`; the body is closed by the opener's own closer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Gemma4CallBody {
    Braced,
    Parenthesized,
}

impl Gemma4CallBody {
    fn closer(self) -> char {
        match self {
            Self::Braced => '}',
            Self::Parenthesized => ')',
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Gemma4ArgsScanState {
    scanned_len: usize,
    in_string: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
enum Gemma4Mode {
    #[default]
    Text,
    Reasoning,
    Header,
    ToolCall {
        name: String,
        body: Gemma4CallBody,
        args_scan: Gemma4ArgsScanState,
    },
}

/// Unified parser for Google Gemma4 models.
///
/// Original Python implementation:
/// <https://github.com/vllm-project/vllm/blob/main/vllm/parser/gemma4.py>
///
/// Handles Gemma4 reasoning and function-call formats:
///
/// `<|channel>thought\nreasoning<channel|>`
///
/// `<|tool_call>call:func_name{key:<|"|>value<|"|>}<tool_call|>`
///
/// Some checkpoints write the body in parentheses (`call:func_name(...)`) or
/// omit it (`call:func_name<tool_call|>`); both are accepted.
///
/// Arguments are emitted only after a full Gemma4 tool call is parsed.
pub struct Gemma4UnifiedParser {
    buffer: DecodedText,
    /// Opener and header of the open tool call, returned by `reset` if the call
    /// fails to parse.
    open_call: DecodedText,
    mode: Gemma4Mode,
    emitted_tool_count: usize,
    tokenizer: DynTokenizer,
    channel_start_token_id: u32,
    channel_end_token_id: u32,
}

impl Gemma4UnifiedParser {
    /// Create a Gemma4 parser.
    pub fn new(_tools: &[Tool], tokenizer: DynTokenizer) -> Result<Self> {
        let channel_start_token_id = token_id(tokenizer.as_ref(), CHANNEL_START)?;
        let channel_end_token_id = token_id(tokenizer.as_ref(), CHANNEL_END)?;

        Ok(Self {
            buffer: DecodedText::default(),
            open_call: DecodedText::default(),
            mode: Gemma4Mode::default(),
            emitted_tool_count: 0,
            channel_start_token_id,
            channel_end_token_id,
            tokenizer,
        })
    }

    fn apply_event(
        &mut self,
        event: Gemma4Event,
        piece: DecodedText,
        output: &mut UnifiedParserOutput,
    ) -> Result<()> {
        match event {
            Gemma4Event::Text => output.push_text(piece),
            Gemma4Event::Reasoning => output.push_reasoning(piece),
            // Reasoning markers are drained and dropped with their tokens.
            Gemma4Event::ReasoningStart => self.mode = Gemma4Mode::Reasoning,
            Gemma4Event::ReasoningEnd => self.mode = Gemma4Mode::Text,
            Gemma4Event::ToolCallStart => {
                self.open_call = piece;
                self.mode = Gemma4Mode::Header;
            }
            Gemma4Event::ToolCallHeader { name, body } => {
                self.open_call.append(piece);
                self.mode = Gemma4Mode::ToolCall {
                    name,
                    body,
                    args_scan: Gemma4ArgsScanState::default(),
                };
            }
            Gemma4Event::ToolCall { args } => {
                let mode = std::mem::replace(&mut self.mode, Gemma4Mode::Text);
                let Gemma4Mode::ToolCall { name, .. } = mode else {
                    return Err(parsing_failed!(
                        "Gemma4 arguments without an active tool call"
                    ));
                };
                self.push_call(name, &args, output)?;
            }
            Gemma4Event::NameOnlyToolCall { name } => {
                self.mode = Gemma4Mode::Text;
                self.push_call(name, &Map::new(), output)?;
            }
        }
        Ok(())
    }

    fn push_call(
        &mut self,
        name: String,
        args: &Map<String, Value>,
        output: &mut UnifiedParserOutput,
    ) -> Result<()> {
        self.open_call.clear();
        // The template renders its own object literal, not JSON, so the no-JSON default applies.
        let arguments = JsonStyle::Spaced
            .to_string(args)
            .map_err(|error| parsing_failed!("failed to serialize arguments: {}", error))?;

        output.push_call(ToolCallDelta {
            tool_index: self.emitted_tool_count,
            name: Some(name),
            arguments,
        });
        self.emitted_tool_count += 1;
        Ok(())
    }

    fn initialize_mode(&mut self, prompt_token_ids: &[u32]) {
        self.mode = match last_reasoning_boundary(
            prompt_token_ids,
            self.channel_start_token_id,
            self.channel_end_token_id,
            self.tokenizer.as_ref(),
        ) {
            Some(true) => Gemma4Mode::Reasoning,
            Some(false) | None => Gemma4Mode::Text,
        };
    }

    fn reset(&mut self) -> DecodedText {
        let mut raw = match std::mem::take(&mut self.mode) {
            Gemma4Mode::Text => DecodedText::default(),
            Gemma4Mode::Reasoning => DecodedText::unattributed(REASONING_START),
            Gemma4Mode::Header | Gemma4Mode::ToolCall { .. } => self.open_call.take(),
        };
        raw.append(self.buffer.take());
        self.emitted_tool_count = 0;
        raw
    }

    pub fn create(ctx: UnifiedParserContext<'_>) -> Result<Box<dyn UnifiedParser>> {
        Ok(Box::new(Self::new(ctx.tools, ctx.tokenizer)?))
    }
}

/// The parser reads the name up to the opening brace. An unconstrained JSON
/// value here could turn `call:lookuptrue` into a call of a different name.
fn call_tag(tool: FunctionToolParam) -> output_grammar::Result<TagFormat> {
    let function = tool.function;
    let arguments = match (function.strict, function.parameters) {
        (Some(true), Some(mut schema @ Value::Object(_))) => {
            let root = SchemaRoot::new(&schema);
            if root.options(&schema).iter().any(|option| option.ty != JsonType::Object) {
                return Err(OutputGrammarError::UnsupportedRequest(
                    "Gemma 4 tool parameters must describe an object",
                ));
            }
            if !supports_exclusions(&schema, JsonSchemaStyle::Gemma) {
                return Err(OutputGrammarError::UnsupportedRequest(
                    "Gemma 4 cannot enforce minLength or maxLength on strict tool arguments",
                ));
            }
            // The template sorts keys recursively. XGrammar's `any_order`
            // relaxes required-key presence and uniqueness, even for strict tools.
            schema.sort_all_objects();
            schema
        }
        _ => JsonType::Object.any_schema(),
    };
    let content = JsonSchemaFormat::new(arguments)
        .with_style(JsonSchemaStyle::Gemma)
        .with_excludes(&CONTROL_MARKERS);
    Ok(TagFormat::new(
        format!("{TOOL_CALL_START}{CALL_PREFIX}{}", function.name),
        Format::JsonSchema(content),
        TOOL_CALL_END,
    ))
}

// XGrammar drops string bounds with exclusions. Gemma always excludes its
// string delimiter, even without user exclusions. Plain JSON also bypasses
// exclusions for patterns and formats.
fn supports_exclusions(schema: &Value, style: JsonSchemaStyle) -> bool {
    let supported = |child: &Value| supports_exclusions(child, style);
    match schema {
        Value::Array(items) => items.iter().all(supported),
        Value::Object(fields) => fields.iter().all(|(key, value)| match (key.as_str(), value) {
            ("minLength", Value::Number(n)) => n.as_f64() == Some(0.0),
            ("maxLength", Value::Number(_)) => false,
            ("pattern" | "format", Value::String(_)) => style != JsonSchemaStyle::Json,
            ("patternProperties", Value::Object(_)) if style == JsonSchemaStyle::Json => false,
            ("const" | "enum" | "default" | "examples", _) => true,
            (
                "properties" | "patternProperties" | "$defs" | "definitions" | "dependentSchemas",
                Value::Object(map),
            ) => map.values().all(supported),
            _ => supported(value),
        }),
        _ => true,
    }
}

// The streaming parser sees decoded text, not which grammar branch matched.
// A sequence can spell a marker across children even if each child is safe.
fn protect_answer(answer: &mut Format) -> output_grammar::Result<()> {
    let excludes = match answer {
        Format::Or(choices) => return choices.elements.iter_mut().try_for_each(protect_answer),
        Format::ConstString(text) => {
            if CONTROL_MARKERS.iter().any(|marker| text.value.contains(marker)) {
                return Err(OutputGrammarError::UnsupportedRequest(
                    "Gemma 4 answer choices cannot contain tool or channel markers when tools are enabled",
                ));
            }
            return Ok(());
        }
        Format::AnyText(text) => &mut text.excludes,
        Format::JsonSchema(schema)
            if schema.style == JsonSchemaStyle::Json
                && supports_exclusions(&schema.json_schema, schema.style) =>
        {
            &mut schema.excludes
        }
        _ => {
            return Err(OutputGrammarError::UnsupportedRequest(
                "Gemma 4 cannot exclude tool and channel markers from this answer constraint; \
                 set `tool_choice` to \"none\" or change the constraint",
            ));
        }
    };
    excludes.extend(CONTROL_MARKERS.map(str::to_owned));
    Ok(())
}

impl UnifiedParser for Gemma4UnifiedParser {
    fn initialize(&mut self, prompt_token_ids: &[u32]) -> Result<()> {
        self.buffer.clear();
        self.open_call.clear();
        self.emitted_tool_count = 0;
        self.initialize_mode(prompt_token_ids);
        Ok(())
    }

    fn preserve_special_tokens(&self) -> bool {
        true
    }

    fn build_output_grammar(
        &self,
        ctx: &OutputGrammarContext<'_>,
    ) -> output_grammar::Result<Option<BuiltOutputGrammar>> {
        let Some(normalized) = output_grammar::normalize_tool_choice(ctx)? else {
            return Ok(None);
        };
        // An empty auto allow-list behaves like `none`: leave the request's
        // own answer constraint in place.
        if normalized.function_tools.is_empty() {
            return Ok(None);
        }

        let tags = normalized
            .function_tools
            .into_iter()
            .map(call_tag)
            .collect::<output_grammar::Result<_>>()?;
        let single_call = normalized.choice.is_forced() || !ctx.parallel_tool_calls;
        let visible = match (normalized.choice, ctx.answer) {
            (BuilderToolChoice::Auto, None) => Format::TriggeredTags(
                TriggeredTagsFormat::new(&[TOOL_CALL_START], tags)
                    .with_excludes(&[CHANNEL_START, CHANNEL_END])
                    .with_stop_after_first(single_call),
            ),
            // Triggered tags resume free text after a call. A calls-only
            // branch must not permit an unconstrained answer in that tail.
            (BuilderToolChoice::Auto, Some(answer)) => {
                let mut answer = answer.clone();
                protect_answer(&mut answer)?;
                Format::or(vec![
                    Format::tags_with_separator(tags, "", true, single_call),
                    answer,
                ])
            }
            (BuilderToolChoice::Required | BuilderToolChoice::Forced, _) => {
                Format::tags_with_separator(tags, "", true, single_call)
            }
        };
        let thought = |begin| {
            Format::tag(
                begin,
                Format::any_text_excluding(&[CHANNEL_START, CHANNEL_END, TOOL_CALL_START]),
                CHANNEL_END,
            )
        };
        let reasoning = match self.mode {
            Gemma4Mode::Reasoning => thought(""),
            _ => Format::optional(thought(REASONING_START)),
        };
        Ok(Some(BuiltOutputGrammar::from_token_zero(Format::sequence(
            vec![reasoning, visible],
        ))))
    }

    fn parse_into(&mut self, delta: DecodedText, output: &mut UnifiedParserOutput) -> Result<()> {
        self.buffer.append(delta);

        while let Some((event, consumed_len)) = {
            parse_buffered_event(&self.buffer.text, |input| {
                parse_next_gemma4_event(input, &mut self.mode)
            })?
        } {
            // A completed call's text is dropped with its tokens, so it is not
            // copied out of the buffer.
            let piece = match event {
                Gemma4Event::ToolCall { .. } | Gemma4Event::NameOnlyToolCall { .. } => {
                    self.buffer.discard_prefix(consumed_len);
                    DecodedText::default()
                }
                _ => self.buffer.drain_prefix(consumed_len),
            };
            self.apply_event(event, piece, output)?;
        }

        Ok(())
    }

    fn finish(&mut self) -> Result<UnifiedParserOutput> {
        let mut output = UnifiedParserOutput::default();

        match &self.mode {
            Gemma4Mode::Text => output.push_text(self.buffer.take()),
            Gemma4Mode::Reasoning => output.push_reasoning(self.buffer.take()),
            Gemma4Mode::Header | Gemma4Mode::ToolCall { .. } => {
                return Err(UnifiedParserError::IncompleteToolCall { parser: "Gemma4" });
            }
        }

        let _ = self.reset();
        Ok(output)
    }

    fn reset(&mut self) -> DecodedText {
        Gemma4UnifiedParser::reset(self)
    }
}

/// Parse one Gemma4 event from buffered streaming input.
fn parse_next_gemma4_event(
    input: &mut Gemma4Input<'_>,
    mode: &mut Gemma4Mode,
) -> ModalResult<Gemma4Event> {
    match mode {
        Gemma4Mode::Text => parse_text_event(input),
        Gemma4Mode::Reasoning => parse_reasoning_event(input),
        Gemma4Mode::Header => tool_call_header_event(input),
        Gemma4Mode::ToolCall {
            body, args_scan, ..
        } => tool_call_args_event(input, *body, args_scan),
    }
}

/// Parse a Gemma4 text-mode event.
fn parse_text_event(input: &mut Gemma4Input<'_>) -> ModalResult<Gemma4Event> {
    alt((
        reasoning_start_event,
        tool_call_start_event,
        safe_text_event,
    ))
    .parse_next(input)
}

/// Parse a Gemma4 reasoning-mode event.
fn parse_reasoning_event(input: &mut Gemma4Input<'_>) -> ModalResult<Gemma4Event> {
    alt((
        reasoning_end_event,
        tool_call_start_event,
        safe_reasoning_event,
    ))
    .parse_next(input)
}

/// Parse a Gemma4 reasoning start marker.
fn reasoning_start_event(input: &mut Gemma4Input<'_>) -> ModalResult<Gemma4Event> {
    literal(REASONING_START).value(Gemma4Event::ReasoningStart).parse_next(input)
}

/// Parse a Gemma4 reasoning end marker.
fn reasoning_end_event(input: &mut Gemma4Input<'_>) -> ModalResult<Gemma4Event> {
    alt((literal(FRAMED_CHANNEL_END), literal(CHANNEL_END)))
        .value(Gemma4Event::ReasoningEnd)
        .parse_next(input)
}

/// Parse a Gemma4 tool-call start marker.
fn tool_call_start_event(input: &mut Gemma4Input<'_>) -> ModalResult<Gemma4Event> {
    literal(TOOL_CALL_START).value(Gemma4Event::ToolCallStart).parse_next(input)
}

/// Parse a Gemma4 tool-call header, or a whole name-only call.
fn tool_call_header_event(input: &mut Gemma4Input<'_>) -> ModalResult<Gemma4Event> {
    let (name, body) = seq!(
        _: alt((literal(CALL_PREFIX), literal(BARE_CALL_PREFIX))),
        gemma4_tool_name,
        alt((
            literal("{").value(Some(Gemma4CallBody::Braced)),
            literal("(").value(Some(Gemma4CallBody::Parenthesized)),
            literal(TOOL_CALL_END).value(None),
        )),
    )
    .parse_next(input)?;
    Ok(match body {
        Some(body) => Gemma4Event::ToolCallHeader { name, body },
        None => Gemma4Event::NameOnlyToolCall { name },
    })
}

/// Parse complete Gemma4 tool-call arguments.
fn tool_call_args_event(
    input: &mut Gemma4Input<'_>,
    body: Gemma4CallBody,
    args_scan: &mut Gemma4ArgsScanState,
) -> ModalResult<Gemma4Event> {
    let raw_args = gemma4_raw_args_until_tool_call_end(input, args_scan)?;
    let Some(args_input) = raw_args.strip_suffix(body.closer()) else {
        return Err(ErrMode::Cut(ContextError::new()));
    };
    let args = parse_gemma4_args(args_input)?;

    Ok(Gemma4Event::ToolCall { args })
}

/// Parse a Gemma4 tool name, up to the call body opener or the end marker.
fn gemma4_tool_name(input: &mut Gemma4Input<'_>) -> ModalResult<String> {
    let name = take_till(1.., ['{', '(', '<']).parse_next(input)?.trim();
    if name.is_empty() {
        return Err(ErrMode::Cut(ContextError::new()));
    }
    Ok(name.to_string())
}

/// Parse a safe text run before the next Gemma4 marker.
fn safe_text_event(input: &mut Gemma4Input<'_>) -> ModalResult<Gemma4Event> {
    safe_text_len_mul(input, &[REASONING_START, TOOL_CALL_START]).map(|_| Gemma4Event::Text)
}

/// Parse a safe reasoning run before the next Gemma4 marker.
fn safe_reasoning_event(input: &mut Gemma4Input<'_>) -> ModalResult<Gemma4Event> {
    safe_text_len_mul(input, &[FRAMED_CHANNEL_END, CHANNEL_END, TOOL_CALL_START])
        .map(|_| Gemma4Event::Reasoning)
}

/// Parse raw Gemma4 arguments through the first end marker outside a Gemma string.
fn gemma4_raw_args_until_tool_call_end<'i>(
    input: &mut Gemma4Input<'i>,
    state: &mut Gemma4ArgsScanState,
) -> ModalResult<&'i str> {
    let text = **input;
    if state.scanned_len > text.len() {
        return incomplete();
    }

    loop {
        let rest = &text[state.scanned_len..];
        if state.in_string {
            let Some(string_delim) = rest.find(STRING_DELIM) else {
                state.scanned_len = safe_scan_len(text, state.scanned_len, &[STRING_DELIM]);
                return incomplete();
            };

            state.scanned_len += string_delim + STRING_DELIM.len();
            state.in_string = false;
            continue;
        }

        let next_string_delim = rest.find(STRING_DELIM);
        let next_tool_call_end = rest.find(TOOL_CALL_END);
        match (next_string_delim, next_tool_call_end) {
            (Some(string_delim), Some(tool_call_end)) if tool_call_end < string_delim => {
                let end = state.scanned_len + tool_call_end;
                state.scanned_len = end + TOOL_CALL_END.len();
                input.next_slice(state.scanned_len);
                return Ok(&text[..end]);
            }
            (Some(string_delim), _) => {
                state.scanned_len += string_delim + STRING_DELIM.len();
                state.in_string = true;
            }
            (None, Some(tool_call_end)) => {
                let end = state.scanned_len + tool_call_end;
                state.scanned_len = end + TOOL_CALL_END.len();
                input.next_slice(state.scanned_len);
                return Ok(&text[..end]);
            }
            (None, None) => {
                state.scanned_len =
                    safe_scan_len(text, state.scanned_len, &[STRING_DELIM, TOOL_CALL_END]);
                return incomplete();
            }
        }
    }
}

/// Return the scan length while holding back a split marker prefix.
fn safe_scan_len(text: &str, start: usize, markers: &[&str]) -> usize {
    let max_partial = markers
        .iter()
        .map(|marker| partial_prefix_len(&text[start..], marker))
        .max()
        .unwrap_or(0);
    text.len() - max_partial
}

/// Parse complete Gemma4 custom key-value arguments.
fn parse_gemma4_args(args: &str) -> ModalResult<Map<String, Value>> {
    let mut input = args;
    terminated(gemma4_args, eof).parse_next(&mut input)
}

/// Parse Gemma4's custom key-value argument object content.
fn gemma4_args(input: &mut &str) -> ModalResult<Map<String, Value>> {
    let pairs: Vec<(String, Value)> = delimited(
        ws0,
        terminated(
            separated(0.., gemma4_pair, comma_separator),
            opt(comma_separator),
        ),
        ws0,
    )
    .parse_next(input)?;
    Ok(pairs.into_iter().collect())
}

/// Parse a Gemma4 key-value pair.
fn gemma4_pair(input: &mut &str) -> ModalResult<(String, Value)> {
    let (key, value) = seq!(
        _: ws0,
        gemma4_key,
        _: ws0,
        _: literal(":"),
        _: ws0,
        gemma4_value,
    )
    .parse_next(input)?;
    Ok((key, value))
}

/// Parse a Gemma4 bare key.
fn gemma4_key(input: &mut &str) -> ModalResult<String> {
    let key = take_till(1.., |char: char| char == ':').parse_next(input)?.trim();
    if key.is_empty() {
        return Err(ErrMode::Cut(ContextError::new()));
    }
    Ok(key.to_string())
}

/// Parse a Gemma4 value.
fn gemma4_value(input: &mut &str) -> ModalResult<Value> {
    alt((
        gemma4_string.map(|value: &str| Value::String(value.to_string())),
        gemma4_object.map(Value::Object),
        gemma4_array_value.map(Value::Array),
        gemma4_bare_value,
    ))
    .parse_next(input)
}

/// Parse a Gemma4 string delimited by `<|"|>`.
fn gemma4_string<'i>(input: &mut &'i str) -> ModalResult<&'i str> {
    delimited(
        literal(STRING_DELIM),
        take_until(0.., STRING_DELIM),
        literal(STRING_DELIM),
    )
    .parse_next(input)
}

/// Parse a nested Gemma4 object.
fn gemma4_object(input: &mut &str) -> ModalResult<Map<String, Value>> {
    literal("{").parse_next(input)?;
    let _guard = ParserRecursionGuard::enter()?;
    terminated(gemma4_args, literal("}")).parse_next(input)
}

/// Parse a Gemma4 array value.
fn gemma4_array_value(input: &mut &str) -> ModalResult<Vec<Value>> {
    literal("[").parse_next(input)?;
    let _guard = ParserRecursionGuard::enter()?;
    terminated(gemma4_array_content, literal("]")).parse_next(input)
}

/// Parse Gemma4 array content.
fn gemma4_array_content(input: &mut &str) -> ModalResult<Vec<Value>> {
    delimited(
        ws0,
        terminated(
            separated(0.., gemma4_value, comma_separator),
            opt(comma_separator),
        ),
        ws0,
    )
    .parse_next(input)
}

/// Parse a Gemma4 bare scalar.
fn gemma4_bare_value(input: &mut &str) -> ModalResult<Value> {
    take_till(1.., |char: char| matches!(char, ',' | '}' | ']'))
        .map(parse_gemma4_scalar)
        .parse_next(input)
}

/// Parse a Gemma4 comma separator.
fn comma_separator(input: &mut &str) -> ModalResult<()> {
    delimited(ws0, literal(","), ws0).void().parse_next(input)
}

fn parse_gemma4_scalar(value: &str) -> Value {
    let value = value.trim();
    if value.is_empty() {
        return Value::String(String::new());
    }
    if value == "true" {
        return Value::Bool(true);
    }
    if value == "false" {
        return Value::Bool(false);
    }
    if matches!(value, "null" | "none" | "nil" | "NULL" | "None" | "NIL") {
        return Value::Null;
    }
    if value.contains(['.', 'e', 'E']) {
        if let Ok(parsed) = value.parse::<f64>()
            && let Some(number) = Number::from_f64(parsed)
        {
            return Value::Number(number);
        }
    } else if let Ok(parsed) = value.parse::<i64>() {
        return Value::Number(Number::from(parsed));
    }

    Value::String(value.to_string())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use serde_json::{Value, json};
    use sonar_tokenizer::test_utils::{TestTokenizer, decode_chunks};
    use sonar_tokenizer::{DecodedText, TokenAnchor, TokenAttribution};
    use thiserror_ext::AsReport;
    use winnow::combinator::{eof, terminated};
    use winnow::error::ErrMode;
    use winnow::prelude::*;
    use xgrammar_structural_tag::format::Format;
    use xgrammar_structural_tag::{AllowedToolRef, AllowedToolsMode, ToolChoice};

    use super::{
        CHANNEL_END, CHANNEL_START, Gemma4UnifiedParser, ToolCallDelta, UnifiedParser,
        UnifiedParserOutput, gemma4_array_content, parse_gemma4_args,
    };
    use crate::output_grammar::{
        GrammarCoverage, OutputGrammarContext, OutputGrammarError, ToolStrictLevel,
    };
    use crate::tool::Tool;
    use crate::unified::{UnifiedParserError, UnifiedParserEvent, parsing_failed};
    use crate::utils::recursion::MAX_PARSER_RECURSION_DEPTH;

    const CHANNEL_START_ID: u32 = 256;
    const CHANNEL_END_ID: u32 = 257;
    const TURN_BOUNDARY_ID: u32 = 258;

    fn tokenizer() -> TestTokenizer {
        TestTokenizer::new()
            .with_special_token(CHANNEL_START, CHANNEL_START_ID)
            .with_special_token(CHANNEL_END, CHANNEL_END_ID)
            .with_special_token("<turn-boundary>", TURN_BOUNDARY_ID)
    }

    trait UnifiedParserTestExt {
        fn parse_chunk(&mut self, chunk: &str) -> super::Result<UnifiedParserOutput>;
        fn parse_complete(&mut self, text: &str) -> super::Result<UnifiedParserOutput>;
    }

    impl UnifiedParserTestExt for Gemma4UnifiedParser {
        fn parse_chunk(&mut self, chunk: &str) -> super::Result<UnifiedParserOutput> {
            let mut output = UnifiedParserOutput::default();
            self.parse_into(DecodedText::unattributed(chunk), &mut output)?;
            Ok(output)
        }

        fn parse_complete(&mut self, text: &str) -> super::Result<UnifiedParserOutput> {
            let mut output = self.parse_chunk(text)?;
            output.append(self.finish()?);
            Ok(output)
        }
    }

    trait UnifiedOutputTestExt {
        fn normal_text(&self) -> String;
        fn reasoning_text(&self) -> String;
        fn calls(&self) -> Vec<&ToolCallDelta>;
        fn coalesce(self) -> Self;
    }

    impl UnifiedOutputTestExt for UnifiedParserOutput {
        fn normal_text(&self) -> String {
            self.events
                .iter()
                .filter_map(|event| match event {
                    UnifiedParserEvent::Text { text: piece, .. } => Some(piece.text.as_str()),
                    UnifiedParserEvent::Reasoning(_) | UnifiedParserEvent::ToolCall(_) => None,
                })
                .collect()
        }

        fn reasoning_text(&self) -> String {
            self.events
                .iter()
                .filter_map(|event| match event {
                    UnifiedParserEvent::Reasoning(piece) => Some(piece.text.as_str()),
                    UnifiedParserEvent::Text { .. } | UnifiedParserEvent::ToolCall(_) => None,
                })
                .collect()
        }

        fn calls(&self) -> Vec<&ToolCallDelta> {
            self.events
                .iter()
                .filter_map(|event| match event {
                    UnifiedParserEvent::Text { .. } | UnifiedParserEvent::Reasoning(_) => None,
                    UnifiedParserEvent::ToolCall(call) => Some(call),
                })
                .collect()
        }

        fn coalesce(self) -> Self {
            self
        }
    }

    fn parse_gemma4_array(array: &str) -> super::Result<Vec<Value>> {
        let mut input = array;
        match terminated(gemma4_array_content, eof).parse_next(&mut input) {
            Ok(value) => Ok(value),
            Err(ErrMode::Incomplete(_)) => Err(parsing_failed!("incomplete Gemma4 array")),
            Err(ErrMode::Backtrack(error) | ErrMode::Cut(error)) => {
                Err(parsing_failed!("{}", error))
            }
        }
    }

    fn test_tools() -> Vec<Tool> {
        vec![
            Tool {
                name: "get_weather".to_string(),
                description: None,
                parameters: json!({ "type": "object" }),
                strict: None,
                defer_loading: None,
            },
            Tool {
                name: "get_time".to_string(),
                description: None,
                parameters: json!({ "type": "object" }),
                strict: None,
                defer_loading: None,
            },
            Tool {
                name: "write_file".to_string(),
                description: None,
                parameters: json!({ "type": "object" }),
                strict: None,
                defer_loading: None,
            },
            Tool {
                name: "Edit".to_string(),
                description: None,
                parameters: json!({ "type": "object" }),
                strict: None,
                defer_loading: None,
            },
            Tool {
                name: "search".to_string(),
                description: None,
                parameters: json!({ "type": "object" }),
                strict: None,
                defer_loading: None,
            },
            Tool {
                name: "set".to_string(),
                description: None,
                parameters: json!({ "type": "object" }),
                strict: None,
                defer_loading: None,
            },
            Tool {
                name: "get_status".to_string(),
                description: None,
                parameters: json!({ "type": "object" }),
                strict: None,
                defer_loading: None,
            },
            Tool {
                name: "todowrite".to_string(),
                description: None,
                parameters: json!({ "type": "object" }),
                strict: None,
                defer_loading: None,
            },
        ]
    }

    fn test_parser() -> Gemma4UnifiedParser {
        Gemma4UnifiedParser::new(&test_tools(), Arc::new(tokenizer())).unwrap()
    }

    #[test]
    fn gemma4_prefilled_thought_leads_to_a_single_braced_call() {
        let mut parser = test_parser();
        parser.initialize(&[CHANNEL_START_ID]).unwrap();
        let tools = &test_tools()[..2];
        let choice = ToolChoice::allowed_tools(
            AllowedToolsMode::Required,
            vec![AllowedToolRef::function("get_time")],
        );
        let ctx = OutputGrammarContext {
            tools,
            tool_choice: &choice,
            tool_strict_level: ToolStrictLevel::Auto,
            parallel_tool_calls: false,
            answer: None,
            commentary: None,
        };
        let grammar = parser.build_output_grammar(&ctx).unwrap().unwrap();
        assert_eq!(grammar.coverage, GrammarCoverage::FromTokenZero);
        let Format::Sequence(sequence) = grammar.format else {
            panic!("expected reasoning followed by calls");
        };
        assert_eq!(
            sequence.elements[0],
            Format::tag(
                "",
                Format::any_text_excluding(&[CHANNEL_START, CHANNEL_END, "<|tool_call>"]),
                CHANNEL_END,
            )
        );
        let Format::TagsWithSeparator(calls) = &sequence.elements[1] else {
            panic!("expected calls only");
        };
        assert!(calls.at_least_one && calls.stop_after_first);
        let [call] = &calls.tags[..] else {
            panic!("expected just the allowed tool");
        };
        assert_eq!(call.begin, "<|tool_call>call:get_time".into());
        let Format::JsonSchema(arguments) = call.content.as_ref() else {
            panic!("expected braced arguments");
        };
        assert_eq!(
            arguments.json_schema,
            json!({"type": "object", "additionalProperties": true})
        );
        let output = parser
            .parse_complete("Check time.<channel|><|tool_call>call:get_time{}<tool_call|>")
            .unwrap();
        assert_eq!(output.reasoning_text(), "Check time.");
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_time"));
        assert_eq!(output.calls()[0].arguments, "{}");
    }

    #[test]
    fn gemma4_leaves_unconstrained_and_no_call_requests_alone() {
        let parser = test_parser();
        let tools = test_tools();
        let answer = Format::json_schema(json!({"type": "object"}));
        let ctx = OutputGrammarContext {
            tools: &tools,
            tool_choice: &ToolChoice::auto(),
            tool_strict_level: ToolStrictLevel::Auto,
            parallel_tool_calls: true,
            answer: None,
            commentary: None,
        };
        assert_eq!(parser.build_output_grammar(&ctx).unwrap(), None);
        let empty = ToolChoice::allowed_tools(AllowedToolsMode::Auto, vec![]);
        for (tools, choice) in [
            (&tools[..], ToolChoice::none()),
            (&tools[..], empty),
            (&[][..], ToolChoice::auto()),
        ] {
            let request = OutputGrammarContext {
                tools,
                tool_choice: &choice,
                answer: Some(&answer),
                ..ctx
            };
            assert_eq!(parser.build_output_grammar(&request).unwrap(), None);
        }
    }

    #[test]
    fn gemma4_auto_answers_cannot_bypass_allowed_tools() {
        let parser = test_parser();
        let tools = test_tools();
        let choice = ToolChoice::allowed_tools(
            AllowedToolsMode::Auto,
            vec![AllowedToolRef::function("get_time")],
        );
        let build = |answer: &Format| {
            parser.build_output_grammar(&OutputGrammarContext {
                tools: &tools,
                tool_choice: &choice,
                tool_strict_level: ToolStrictLevel::Auto,
                parallel_tool_calls: true,
                answer: Some(answer),
                commentary: None,
            })
        };
        let choices = |value: &str| {
            Format::or(vec![
                Format::const_string("yes"),
                Format::const_string(value),
            ])
        };
        for answer in [
            choices("<|tool_call>call:other{}<tool_call|>"),
            choices("prefix <|channel>thought\nhidden<channel|>"),
            Format::sequence(vec![
                Format::const_string("<|tool"),
                Format::const_string("_call>"),
            ]),
            Format::regex(".*"),
            Format::json_schema(json!({"properties":{"msg":{"type":"string","pattern":".*"}}})),
            Format::json_schema(json!({"$defs":{"msg":{"type":"string","format":"uri"}}})),
            Format::json_schema(json!({"type":"array","items":{"type":"string","maxLength":5}})),
        ] {
            assert!(
                matches!(
                    build(&answer),
                    Err(OutputGrammarError::UnsupportedRequest(_))
                ),
                "{answer:?}"
            );
        }

        let safe = choices("no");
        let Format::Sequence(sequence) = build(&safe).unwrap().unwrap().format else {
            panic!("expected reasoning followed by visible output");
        };
        let Format::Or(visible) = &sequence.elements[1] else {
            panic!("expected tool or answer alternatives");
        };
        assert_eq!(visible.elements[1], safe);
        let Format::TagsWithSeparator(calls) = &visible.elements[0] else {
            panic!("expected calls");
        };
        assert_eq!(calls.tags.len(), 1);
        assert_eq!(calls.tags[0].begin, "<|tool_call>call:get_time".into());
    }

    #[test]
    fn gemma4_rejects_strict_arguments_that_could_extend_the_name() {
        let mut tools = test_tools();
        tools[0].strict = Some(true);
        tools[0].parameters = json!({"anyOf": [{"type": "object"}, {"type": "boolean"}]});
        let result = test_parser().build_output_grammar(&OutputGrammarContext {
            tools: &tools,
            tool_choice: &ToolChoice::function("get_weather"),
            tool_strict_level: ToolStrictLevel::Auto,
            parallel_tool_calls: true,
            answer: None,
            commentary: None,
        });
        assert!(matches!(
            result,
            Err(OutputGrammarError::UnsupportedRequest(_))
        ));
    }

    #[test]
    fn gemma4_create_requires_channel_start_token() {
        let error = match Gemma4UnifiedParser::new(&test_tools(), Arc::new(TestTokenizer::new())) {
            Ok(_) => panic!("expected missing token error"),
            Err(error) => error,
        };

        assert!(matches!(
            error,
            UnifiedParserError::MissingToken { token } if token == CHANNEL_START
        ));
    }

    fn collect_stream(chunks: &[&str]) -> UnifiedParserOutput {
        let mut parser = test_parser();
        let mut output = UnifiedParserOutput::default();
        for chunk in chunks {
            output.append(parser.parse_chunk(chunk).unwrap());
        }
        output.append(parser.finish().unwrap());
        output.coalesce()
    }

    #[test]
    fn gemma4_reasoning_framing_preserves_extra_newlines_at_every_split() {
        let wire = "<|channel>thought\n\n  reason\n\n<channel|>    answer\n";
        for split in 0..=wire.len() {
            let output = collect_stream(&[&wire[..split], &wire[split..]]);
            assert_eq!(output.reasoning_text(), "\n  reason\n", "split {split}");
            assert_eq!(output.normal_text(), "    answer\n", "split {split}");
        }
        let output = collect_stream(&["<|channel>thought\nreason\n<channel"]);
        assert_eq!(output.reasoning_text(), "reason\n<channel");
    }

    fn first_call(output: &UnifiedParserOutput) -> ToolCallDelta {
        (*output.calls().first().expect("expected one tool call")).clone()
    }

    #[test]
    fn gemma4_parse_args_handles_scalars_and_nested_values() {
        let parsed = parse_gemma4_args(
            "name:<|\"|>test<|\"|>,count:42,active:true,score:114.514,nested:{inner:<|\"|>value<|\"|>},items:[<|\"|>a<|\"|>,<|\"|>b<|\"|>]",
        )
        .unwrap();

        assert_eq!(
            Value::Object(parsed),
            json!({
                "name": "test",
                "count": 42,
                "active": true,
                "score": 114.514,
                "nested": { "inner": "value" },
                "items": ["a", "b"],
            })
        );
    }

    #[test]
    fn gemma4_parse_args_handles_empty_arguments() {
        let parsed = parse_gemma4_args("").unwrap();
        assert_eq!(Value::Object(parsed), json!({}));
    }

    #[test]
    fn gemma4_parse_array_handles_bare_values() {
        let parsed = parse_gemma4_array("42,true,114.514").unwrap();
        assert_eq!(Value::Array(parsed), json!([42, true, 114.514]));
    }

    #[test]
    fn gemma4_parser_rejects_excessive_recursion_and_recovers_input() {
        let depth = MAX_PARSER_RECURSION_DEPTH * 2;
        let nested_value = format!("{}0{}", "[".repeat(depth), "]".repeat(depth));
        let input = format!("<|tool_call>call:set{{value:{nested_value}}}<tool_call|>");
        let mut parser = test_parser();

        let error = parser.parse_chunk(&input).unwrap_err();
        assert!(error.to_report_string().contains("parser recursion limit exceeded"));
        assert_eq!(parser.reset().text, input);
    }

    #[test]
    fn gemma4_parse_complete_extracts_single_tool_call() {
        let mut parser = test_parser();
        let output = parser
            .parse_complete("<|tool_call>call:get_weather{location:<|\"|>London<|\"|>}<tool_call|>")
            .unwrap();

        assert!(output.normal_text().is_empty());
        assert_eq!(output.calls().len(), 1);
        assert_eq!(first_call(&output).name.as_deref(), Some("get_weather"));
        assert_eq!(
            serde_json::from_str::<Value>(&first_call(&output).arguments).unwrap(),
            json!({ "location": "London" })
        );
    }

    #[test]
    fn gemma4_accepts_bare_tool_call_opener_at_every_split() {
        let wire = concat!(
            "Hello: world",
            "<|tool_call>:get_weather{location:<|\"|>London<|\"|>}<tool_call|>",
            "<|tool_call>call:set{flag:true}<tool_call|>",
        );
        let assert_output = |output: &UnifiedParserOutput, case: &str| {
            assert_eq!(output.normal_text(), "Hello: world", "{case}");
            let calls = output
                .calls()
                .into_iter()
                .map(|call| {
                    let arguments = serde_json::from_str::<Value>(&call.arguments).unwrap();
                    (call.name.clone(), arguments)
                })
                .collect::<Vec<_>>();
            assert_eq!(
                calls,
                [
                    (
                        Some("get_weather".to_string()),
                        json!({ "location": "London" })
                    ),
                    (Some("set".to_string()), json!({ "flag": true })),
                ],
                "{case}"
            );
        };

        let output = test_parser().parse_complete(wire).unwrap();
        assert_output(&output, "complete");
        for split in 0..=wire.len() {
            let output = collect_stream(&[&wire[..split], &wire[split..]]);
            assert_output(&output, &format!("split {split}"));
        }
    }

    #[test]
    fn gemma4_accepts_parenthesized_and_name_only_calls_at_every_split() {
        let wire = concat!(
            "<|tool_call>call:write_file(content:<|\"|>echo (hi)<|\"|>,mode:0)<tool_call|>",
            "<|tool_call>call:get_status<tool_call|>",
            "<|tool_call>call:set{flag:true}<tool_call|>",
            "done",
        );
        let assert_output = |output: &UnifiedParserOutput, case: &str| {
            assert_eq!(output.normal_text(), "done", "{case}");
            let calls = output
                .calls()
                .into_iter()
                .map(|call| {
                    let arguments = serde_json::from_str::<Value>(&call.arguments).unwrap();
                    (call.tool_index, call.name.clone(), arguments)
                })
                .collect::<Vec<_>>();
            assert_eq!(
                calls,
                [
                    (
                        0,
                        Some("write_file".to_string()),
                        json!({ "content": "echo (hi)", "mode": 0 })
                    ),
                    (1, Some("get_status".to_string()), json!({})),
                    (2, Some("set".to_string()), json!({ "flag": true })),
                ],
                "{case}"
            );
        };

        let output = test_parser().parse_complete(wire).unwrap();
        assert_output(&output, "complete");
        for split in 0..=wire.len() {
            let output = collect_stream(&[&wire[..split], &wire[split..]]);
            assert_output(&output, &format!("split {split}"));
        }
    }

    #[test]
    fn gemma4_parenthesized_call_requires_its_own_closer() {
        let mut parser = test_parser();
        let input = "<|tool_call>call:set(flag:true}<tool_call|>";

        let _error = parser.parse_chunk(input).unwrap_err();
        assert_eq!(parser.reset().text, input);
    }

    #[test]
    fn gemma4_parse_complete_rejects_incomplete_tool_call() {
        let mut parser = test_parser();
        let error = parser
            .parse_complete("<|tool_call>call:get_weather{location:<|\"|>London")
            .unwrap_err();

        assert!(error.to_report_string().contains("incomplete Gemma4 tool call"));
    }

    #[test]
    fn gemma4_streaming_basic_single_tool_call() {
        let output = collect_stream(&[
            "<|tool_call>",
            "call:get_weather{",
            "location:<|\"|>Paris",
            ", France",
            "<|\"|>}",
            "<tool_call|>",
        ]);

        assert!(output.normal_text().is_empty());
        assert_eq!(first_call(&output).name.as_deref(), Some("get_weather"));
        assert_eq!(
            serde_json::from_str::<Value>(&first_call(&output).arguments).unwrap(),
            json!({ "location": "Paris, France" })
        );
    }

    #[test]
    fn gemma4_streaming_text_before_and_after_tool_call() {
        let output = collect_stream(&[
            "Let me check ",
            "the weather. ",
            "<|tool_call>",
            "call:get_weather{",
            "location:<|\"|>London<|\"|>}",
            "<tool_call|><",
            "div>",
        ]);

        assert_eq!(output.normal_text(), "Let me check the weather. <div>");
        assert_eq!(first_call(&output).name.as_deref(), Some("get_weather"));
        assert_eq!(
            serde_json::from_str::<Value>(&first_call(&output).arguments).unwrap(),
            json!({ "location": "London" })
        );
    }

    #[test]
    fn gemma4_streaming_waits_for_complete_tool_call() {
        let mut parser = test_parser();
        let mut output = UnifiedParserOutput::default();

        for chunk in [
            "<|tool_call>",
            "call:get_weather{",
            "location:<|\"|>Paris<|\"|>}",
        ] {
            output.append(parser.parse_chunk(chunk).unwrap());
            assert!(output.calls().is_empty());
        }

        output.append(parser.parse_chunk("<tool_call|>").unwrap());
        let output = output.coalesce();

        assert_eq!(first_call(&output).name.as_deref(), Some("get_weather"));
        assert_eq!(
            serde_json::from_str::<Value>(&first_call(&output).arguments).unwrap(),
            json!({ "location": "Paris" })
        );
    }

    #[test]
    fn gemma4_streaming_handles_boolean_split_across_chunks() {
        let output = collect_stream(&[
            "<|tool_call>",
            "call:search{input:{all:tru",
            "e}}",
            "<tool_call|>",
        ]);

        assert_eq!(first_call(&output).name.as_deref(), Some("search"));
        assert_eq!(
            serde_json::from_str::<Value>(&first_call(&output).arguments).unwrap(),
            json!({ "input": { "all": true } })
        );
    }

    #[test]
    fn gemma4_streaming_handles_false_split_across_chunks() {
        let output = collect_stream(&["<|tool_call>", "call:set{flag:fals", "e}", "<tool_call|>"]);

        assert_eq!(first_call(&output).name.as_deref(), Some("set"));
        assert_eq!(
            serde_json::from_str::<Value>(&first_call(&output).arguments).unwrap(),
            json!({ "flag": false })
        );
    }

    #[test]
    fn gemma4_streaming_handles_number_split_across_chunks() {
        let output = collect_stream(&["<|tool_call>", "call:set{count:4", "2}", "<tool_call|>"]);

        assert_eq!(first_call(&output).name.as_deref(), Some("set"));
        assert_eq!(
            serde_json::from_str::<Value>(&first_call(&output).arguments).unwrap(),
            json!({ "count": 42 })
        );
    }

    #[test]
    fn gemma4_parses_numbers_with_an_exponent() {
        let output = collect_stream(&[
            "<|tool_call>",
            "call:set{small:1e-05,large:[1e+21,2E3],name:eel}",
            "<tool_call|>",
        ]);

        assert_eq!(
            serde_json::from_str::<Value>(&first_call(&output).arguments).unwrap(),
            json!({ "small": 1e-5, "large": [1e21, 2000.0], "name": "eel" })
        );
    }

    #[test]
    fn gemma4_streaming_handles_split_string_delimiter() {
        let output = collect_stream(&[
            "<|tool_call>",
            "call:todowrite{",
            "content:<|\"|>Buy milk<|",
            "\"|>}",
            "<tool_call|>",
        ]);

        assert_eq!(first_call(&output).name.as_deref(), Some("todowrite"));
        assert_eq!(
            serde_json::from_str::<Value>(&first_call(&output).arguments).unwrap(),
            json!({ "content": "Buy milk" })
        );
        assert!(!first_call(&output).arguments.contains("<|"));
    }

    #[test]
    fn gemma4_streaming_handles_split_tool_call_end_marker() {
        let output = collect_stream(&[
            "<|tool_call>",
            "call:get_weather{location:<|\"|>Paris<|\"|>}<tool",
            "_call|>",
        ]);

        assert_eq!(first_call(&output).name.as_deref(), Some("get_weather"));
        assert_eq!(
            serde_json::from_str::<Value>(&first_call(&output).arguments).unwrap(),
            json!({ "location": "Paris" })
        );
    }

    #[test]
    fn gemma4_streaming_handles_end_marker_literal_inside_string() {
        let output = collect_stream(&[
            "<|tool_call>",
            "call:todowrite{",
            "content:<|\"|>literal }<tool_call|> inside",
            "<|\"|>}",
            "<tool_call|>",
        ]);

        assert_eq!(first_call(&output).name.as_deref(), Some("todowrite"));
        assert_eq!(
            serde_json::from_str::<Value>(&first_call(&output).arguments).unwrap(),
            json!({ "content": "literal }<tool_call|> inside" })
        );
    }

    #[test]
    fn gemma4_streaming_handles_html_argument_without_duplication() {
        let output = collect_stream(&[
            "<|tool_call>",
            "call:write_file{",
            "path:<|\"|>index.html<|\"|>,",
            "content:<|\"|><!DOCTYPE html>\n<",
            "html lang=\"zh-CN\">\n<",
            "head>\n    <",
            "meta charset=\"UTF-8\">\n    <",
            "meta name=\"viewport\" content=\"width=device-width\">\n",
            "<|\"|>}",
            "<tool_call|>",
        ]);

        assert_eq!(first_call(&output).name.as_deref(), Some("write_file"));
        assert_eq!(
            serde_json::from_str::<Value>(&first_call(&output).arguments).unwrap(),
            json!({
                "path": "index.html",
                "content": "<!DOCTYPE html>\n<html lang=\"zh-CN\">\n<head>\n    <meta charset=\"UTF-8\">\n    <meta name=\"viewport\" content=\"width=device-width\">\n",
            })
        );
    }

    #[test]
    fn gemma4_streaming_trailing_bare_bool_is_not_duplicated() {
        let output = collect_stream(&[
            "<|tool_call>",
            "call:Edit{",
            "file_path:<|\"|>src/env.py<|\"|>,",
            "old_string:<|\"|>old_val<|\"|>,",
            "new_string:<|\"|>new_val<|\"|>,",
            "replace_all:",
            "false}",
            "<tool_call|>",
        ]);

        assert_eq!(first_call(&output).name.as_deref(), Some("Edit"));
        assert_eq!(
            serde_json::from_str::<Value>(&first_call(&output).arguments).unwrap(),
            json!({
                "file_path": "src/env.py",
                "old_string": "old_val",
                "new_string": "new_val",
                "replace_all": false,
            })
        );
        assert_eq!(
            first_call(&output).arguments.matches("replace_all").count(),
            1
        );
    }

    #[test]
    fn gemma4_finish_flushes_partial_start_marker_as_text() {
        let mut parser = test_parser();
        let mut output = parser.parse_chunk("<").unwrap();
        output.append(parser.finish().unwrap());

        assert_eq!(output.normal_text(), "<");
        assert!(output.calls().is_empty());
    }

    #[test]
    fn gemma4_streaming_emits_reasoning_then_text() {
        let output = collect_stream(&["<|channel>thought\nreason<channel|>answer"]);

        assert_eq!(output.reasoning_text(), "reason");
        assert_eq!(output.normal_text(), "answer");
        assert!(output.calls().is_empty());
    }

    #[test]
    fn gemma4_streaming_holds_split_reasoning_start() {
        let mut parser = test_parser();

        let first = parser.parse_chunk("<|channel>").unwrap();
        assert!(first.events.is_empty());

        let mut output = parser.parse_chunk("thought\nrea").unwrap();
        output.append(parser.parse_chunk("son<channel|>answer").unwrap());
        output.append(parser.finish().unwrap());

        assert_eq!(output.reasoning_text(), "reason");
        assert_eq!(output.normal_text(), "answer");
    }

    #[test]
    fn gemma4_initialize_open_channel_prompt_starts_in_reasoning() {
        let mut parser = test_parser();
        parser.initialize(&[CHANNEL_START_ID, 3000, 3001]).unwrap();

        let output = parser.parse_complete("reason<channel|>answer").unwrap();

        assert_eq!(output.reasoning_text(), "reason");
        assert_eq!(output.normal_text(), "answer");
    }

    #[test]
    fn gemma4_initialize_turn_prompt_starts_in_text() {
        let mut parser = test_parser();
        parser.initialize(&[TURN_BOUNDARY_ID, 3000, 3001]).unwrap();

        let output = parser.parse_complete("<|channel>thought\nreason<channel|>answer").unwrap();

        assert_eq!(output.reasoning_text(), "reason");
        assert_eq!(output.normal_text(), "answer");
    }

    #[test]
    fn gemma4_initialize_special_token_caps_boundary_scan() {
        let mut parser = test_parser();
        parser.initialize(&[CHANNEL_START_ID, 3000, TURN_BOUNDARY_ID, 3001]).unwrap();

        let output = parser.parse_complete("answer").unwrap();

        assert!(output.reasoning_text().is_empty());
        assert_eq!(output.normal_text(), "answer");
    }

    #[test]
    fn gemma4_initialize_closed_channel_prompt_starts_in_text() {
        let mut parser = test_parser();
        parser.initialize(&[CHANNEL_START_ID, 3000, 3001, CHANNEL_END_ID]).unwrap();

        let output = parser.parse_complete("answer").unwrap();

        assert!(output.reasoning_text().is_empty());
        assert_eq!(output.normal_text(), "answer");
    }

    #[test]
    fn gemma4_reasoning_tool_call_implicitly_ends_reasoning() {
        let output = collect_stream(&[
            "<|channel>thought\nNeed weather.",
            "<|tool_call>",
            "call:get_weather{location:<|\"|>Paris<|\"|>}",
            "<tool_call|>",
        ]);

        assert_eq!(output.reasoning_text(), "Need weather.");
        assert!(output.normal_text().is_empty());
        assert_eq!(first_call(&output).name.as_deref(), Some("get_weather"));
        assert_eq!(
            serde_json::from_str::<Value>(&first_call(&output).arguments).unwrap(),
            json!({ "location": "Paris" })
        );
    }

    #[test]
    fn gemma4_bare_channel_start_is_plain_text() {
        let output = collect_stream(&["<|channel>plain"]);

        assert_eq!(output.normal_text(), "<|channel>plain");
        assert!(output.reasoning_text().is_empty());
        assert!(output.calls().is_empty());
    }

    #[test]
    fn gemma4_finish_rejects_complete_args_without_end_marker() {
        let mut parser = test_parser();
        for chunk in ["<|tool_call>", "call:get_status{}"] {
            parser.parse_chunk(chunk).unwrap();
        }

        let error = parser.finish().unwrap_err();

        assert!(error.to_report_string().contains("incomplete Gemma4 tool call"));
    }

    #[test]
    fn gemma4_reset_preserves_internally_buffered_arguments() {
        let mut parser = test_parser();
        for chunk in [
            "<|tool_call>",
            "call:write_file{",
            "content:<|\"|>hello ",
            "world<|\"|>",
        ] {
            parser.parse_chunk(chunk).unwrap();
        }

        let raw = parser.reset();

        assert_eq!(
            raw.text,
            "<|tool_call>call:write_file{content:<|\"|>hello world<|\"|>"
        );
    }

    #[test]
    fn gemma4_reset_preserves_completed_arguments_after_parse_error() {
        let mut parser = test_parser();
        let input = "<|tool_call>call:set{broken}<tool_call|>";

        let _error = parser.parse_chunk(input).unwrap_err();
        let raw = parser.reset();

        assert_eq!(raw.text, input);
    }

    /// A failed call returns its original pieces, so the recovered text keeps
    /// the tokens of the opener and header it had already consumed.
    #[test]
    fn gemma4_reset_keeps_the_attributions_of_a_failed_call() {
        let mut parser = test_parser();
        let chunks = [
            "before<|tool_call>call:ok{}<tool_call|>",
            "<|tool_call>:set",
            "{bro",
            "ken}<tool_call|>",
        ];
        let mut decoded = decode_chunks(&tokenizer(), &chunks);
        let mut expected = DecodedText::default();
        for piece in &decoded[1..] {
            expected.append(piece.clone());
        }
        let last = decoded.pop().unwrap();
        let mut output = UnifiedParserOutput::default();
        for chunk in decoded {
            parser.parse_into(chunk, &mut output).unwrap();
        }
        let _error = parser.parse_into(last, &mut output).unwrap_err();

        // The completed call before it is not returned.
        assert_eq!(parser.reset(), expected);
    }

    #[test]
    fn gemma4_reasoning_events_conserve_token_attributions() {
        let mut parser = test_parser();

        let chunk = |token_id: u32, text: &str| DecodedText {
            text: text.to_string(),
            attributions: [TokenAttribution {
                token_id,
                position: 0,
                anchor: TokenAnchor::Visible { byte_offset: 0 },
            }]
            .into_iter()
            .collect(),
        };
        // A zero-width token inside the reasoning channel counts as reasoning,
        // matching Python's current-state rule.
        let zero_width = |token_id: u32| DecodedText {
            text: String::new(),
            attributions: [TokenAttribution {
                token_id,
                position: 0,
                anchor: TokenAnchor::ZeroWidth { byte_offset: 0 },
            }]
            .into_iter()
            .collect(),
        };

        let mut output = UnifiedParserOutput::default();
        for delta in [
            chunk(1, "<|channel>thought\n"),
            zero_width(2),
            chunk(3, "reason"),
            chunk(4, "<channel|>"),
            chunk(5, "answer"),
            chunk(6, "<|tool_call>"),
            chunk(7, "call:get_weather{location:<|\"|>Paris<|\"|>}"),
            chunk(8, "<tool_call|>"),
        ] {
            parser.parse_into(delta, &mut output).unwrap();
        }
        output.append(parser.finish().unwrap());

        // The reasoning tokens keep their attributions; marker and tool-syntax
        // tokens (1, 4, 6, 7, 8) are dropped with their spans, and text/tool
        // pieces carry no attributions.
        let reasoning_ids: Vec<u32> = output
            .events
            .iter()
            .filter_map(|event| match event {
                UnifiedParserEvent::Reasoning(piece) => Some(piece),
                _ => None,
            })
            .flat_map(|piece| piece.attributions.iter().map(|attr| attr.token_id))
            .collect();
        assert_eq!(reasoning_ids, [2, 3]);
        assert_eq!(output.reasoning_text(), "reason");
        assert_eq!(output.normal_text(), "answer");
        assert_eq!(first_call(&output).name.as_deref(), Some("get_weather"));
    }
}
