use serde_json::json;
use vllm_proxy::main::qwen_bpe;

fn install_test_tokenizer() {
    if qwen_bpe::count_tokens("hello").is_none() {
        qwen_bpe::install(std::path::Path::new("tokenizers/qwen4-35b-a3b-ud-q4_k_xl"))
            .expect("qwen tokenizer");
    }
}

#[test]
fn prompt_count_includes_message_text_and_tool_schema() {
    install_test_tokenizer();
    let messages_only = json!({
        "messages": [
            {"role": "user", "content": "Explain the repository architecture in detail."}
        ]
    });
    let with_tools = json!({
        "messages": [
            {"role": "user", "content": "Explain the repository architecture in detail."}
        ],
        "tools": [{
            "type": "function",
            "function": {
                "name": "Read",
                "description": "Read a file from the workspace and return its contents.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"}
                    }
                }
            }
        }]
    });

    let plain = qwen_bpe::count_chat_prompt_tokens(&messages_only).expect("count messages");
    let tooled = qwen_bpe::count_chat_prompt_tokens(&with_tools).expect("count tools");
    assert!(plain > 0, "message text must count as prompt tokens");
    assert!(
        tooled > plain,
        "tool schema must add prompt tokens, messages={plain} with_tools={tooled}"
    );
}
