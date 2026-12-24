use super::*;
use serde_json::{Value, json};

#[test]
fn stop_and_tools_across_every_boundary() {
    let text = "hello STOP discarded";
    for split in 0..=text.len() {
        let mut stop = text::StopText::new(vec!["STOP".into(), "TOP".into()]);
        let out = stop.push(&text[..split], false) + &stop.push(&text[split..], true);
        assert_eq!(out, "hello ");
        assert!(stop.hit);
    }
    let tools = json!([{"type":"function","function":{"name":"read_file","parameters":{"properties":{"path":{"type":"string"},"lines":{"type":"integer"}},"required":["path"]}}}]);
    let call = "<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.py\n</parameter>\n<parameter=lines>\n12\n</parameter>\n</function>\n</tool_call>";
    for split in 0..=call.len() {
        let mut parser = text::ToolText::new(tools.as_array().unwrap().clone(), vision::Kind::Qwen);
        let (a, _) = parser.push(&call[..split], false).unwrap();
        let (b, _) = parser.push(&call[split..], true).unwrap();
        assert!((a + &b).trim().is_empty());
        assert_eq!(parser.calls.len(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(
                parser.calls[0]["function"]["arguments"].as_str().unwrap()
            )
            .unwrap(),
            json!({"path":"src/main.py","lines":12})
        );
    }
    // a missing required argument goes to the client, which can tell the model to retry
    let mut parser = text::ToolText::new(tools.as_array().unwrap().clone(), vision::Kind::Qwen);
    parser.push("<tool_call>\n<function=read_file>\n<parameter=lines>\n12\n</parameter>\n</function>\n</tool_call>", true).unwrap();
    assert_eq!(parser.calls[0]["function"]["arguments"], json!(r#"{"lines":12}"#));
    // an unknown tool fails once complete (its whole text then goes to the log), naming it
    let call = "<tool_call>\n<function=screenshot>\n<parameter=tab>\nesc\n</parameter>\n</function>\n</tool_call>";
    let mut parser = text::ToolText::new(tools.as_array().unwrap().clone(), vision::Kind::Qwen);
    for c in call.chars().take(call.len() - 1) {
        parser.push(&c.to_string(), false).unwrap();
    }
    let error = parser.push(">", false).unwrap_err();
    assert_eq!(error.message, "Model emitted an unknown tool: screenshot");
    for content in ["a </parameter> </tool_call> b", "日本語 🛠️"] {
        let call = format!(
            "<tool_call>{}</tool_call>",
            json!({"name":"read_file","arguments":{"path":content}})
        );
        for split in call.char_indices().map(|(i, _)| i) {
            let mut parser = text::ToolText::new(tools.as_array().unwrap().clone(), vision::Kind::Qwen);
            parser.push(&call[..split], false).unwrap();
            parser.push(&call[split..], true).unwrap();
            assert_eq!(
                serde_json::from_str::<Value>(
                    parser.calls[0]["function"]["arguments"].as_str().unwrap()
                )
                .unwrap()["path"],
                content
            );
        }
    }
}

#[test]
fn dsml_tool_calls_across_every_boundary() {
    let tools = json!([{"type":"function","function":{"name":"read_file","parameters":{"properties":{"path":{"type":"string"},"lines":{"type":"integer"}}}}},
                       {"type":"function","function":{"name":"bash","parameters":{"properties":{"command":{"type":"string"}}}}}]);
    let text = "Let me look.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read_file\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">src/a b.py</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"lines\" string=\"false\">12</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"bash\">\n<｜DSML｜ parameter name=\"command\" string=\"true\">echo \"x\" </｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    for split in text.char_indices().map(|(i, _)| i) {
        let mut parser = text::ToolText::new(tools.as_array().unwrap().clone(), vision::Kind::DeepSeek);
        let (a, _) = parser.push(&text[..split], false).unwrap();
        let (b, _) = parser.push(&text[split..], true).unwrap();
        assert_eq!(a + &b, "Let me look.");
        assert_eq!(parser.calls.len(), 2);
        let args = |i: usize| serde_json::from_str::<Value>(parser.calls[i]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args(0), json!({"path":"src/a b.py","lines":12}));
        assert_eq!(args(1), json!({"command":"echo \"x\" "}));
        assert_eq!(parser.calls[1]["function"]["name"], "bash");
    }
    // without tools the tags are text; a block that never ends is an error
    let mut parser = text::ToolText::new(Vec::new(), vision::Kind::DeepSeek);
    assert_eq!(parser.push(text, true).unwrap().0, text);
    let mut parser = text::ToolText::new(tools.as_array().unwrap().clone(), vision::Kind::DeepSeek);
    assert!(parser.push("<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"bash\">\n", true).is_err());
}

#[test]
fn dsml_streamed_arguments() {
    let tools = json!([{"type":"function","function":{"name":"write","parameters":{"properties":{"path":{"type":"string"},"content":{"type":"string"},"mode":{"type":"integer"}}}}}]);
    let content = "<html>\n日本語 🛠️ \"q\" \\p </｜DSML｜ param\n</html>\n";
    let invoke = format!("<｜DSML｜ invoke name=\"write\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">a.html</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"content\" string=\"true\">{content}</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"mode\" string=\"false\">420</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n");
    let input = format!("Writing.\n\n<｜DSML｜ calls>\n{invoke}{invoke}</｜DSML｜ calls>");
    let chars = input.chars().collect::<Vec<_>>();
    for size in [1, 2, 7, 31, chars.len()] {
        let mut parser = text::ToolText::new(tools.as_array().unwrap().clone(), vision::Kind::DeepSeek);
        let mut calls = Vec::<Value>::new();
        let mut pieces = vec![0; 2];
        for chunk in chars.chunks(size) {
            let (_, deltas) = parser.push(&chunk.iter().collect::<String>(), false).unwrap();
            for mut delta in deltas {
                let index = delta["index"].as_u64().unwrap() as usize;
                pieces[index] += 1;
                if index == calls.len() {
                    delta.as_object_mut().unwrap().remove("index");
                    calls.push(delta);
                } else {
                    assert!(delta.get("id").is_none());
                    let combined = calls[index]["function"]["arguments"].as_str().unwrap().to_owned()
                        + delta["function"]["arguments"].as_str().unwrap();
                    calls[index]["function"]["arguments"] = json!(combined);
                }
            }
        }
        parser.finish("", false).unwrap();
        assert_eq!(calls, parser.calls);
        assert_eq!(parser.content, "Writing.");
        for call in &calls {
            let args = serde_json::from_str::<Value>(call["function"]["arguments"].as_str().unwrap()).unwrap();
            assert_eq!(args, json!({"path":"a.html","content":content,"mode":420}));
        }
        if size == 1 {
            assert!(pieces.iter().all(|n| *n > 10), "{pieces:?}");
        }
    }
}

#[test]
fn dsml_plain_inner_tags() {
    // the calls DeepSeek's Q2 quant writes with plain inner tags, split at every boundary and streamed a char at a time
    let tools = json!([{"type":"function","function":{"name":"get_weather","parameters":{"properties":{"city":{"type":"string"},"days":{"type":"integer"}}}}}]);
    let tools = tools.as_array().unwrap();
    let invokes = [
        "<invoke name=\"get_weather\">\n<parameter name=\"city\" string=\"false\">Paris</parameter>\n<parameter name=\"days\">3</parameter>\n</invoke>",
        "<｜DSML｜ invoke name=\"get_weather\">\n<parameter name=\"city\">Paris</parameter>\n<parameter name=\"days\">3</parameter>\n</invoke>",
        "<｜DSML｜ invoke name=\"get_weather\">\n<parameter name=\"city\">Paris</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n</｜DSML｜ invoke>",
        "<invoke name=\"get_weather\">\n<parameter name=\"city\">Paris</parameter>\n<parameter name=\"days\">3</parameter>\n</invoke>",
    ];
    let args = |call: &Value| serde_json::from_str::<Value>(call["function"]["arguments"].as_str().unwrap()).unwrap();
    for invoke in invokes {
        let text = format!("I'll check.\n\n<｜DSML｜ calls>\n{invoke}\n</｜DSML｜ calls>");
        for split in text.char_indices().map(|(i, _)| i) {
            let mut parser = text::ToolText::new(tools.clone(), vision::Kind::DeepSeek);
            let (a, _) = parser.push(&text[..split], false).unwrap();
            let (b, _) = parser.push(&text[split..], true).unwrap();
            assert_eq!(a + &b, "I'll check.");
            assert_eq!(parser.calls.len(), 1, "{invoke}");
            assert_eq!(args(&parser.calls[0]), json!({"city":"Paris","days":3}));
        }
        let mut parser = text::ToolText::new(tools.clone(), vision::Kind::DeepSeek);
        let mut streamed = String::new();
        for c in text.chars() {
            for delta in parser.push(&c.to_string(), false).unwrap().1 {
                streamed += delta["function"]["arguments"].as_str().unwrap();
            }
        }
        parser.finish("", false).unwrap();
        assert_eq!(streamed, parser.calls[0]["function"]["arguments"].as_str().unwrap());
    }
    // a DSML parameter's value may hold the plain tags; text that cannot be a parameter fails before the block ends
    let text = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">a</parameter></invoke>b</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    let mut parser = text::ToolText::new(tools.clone(), vision::Kind::DeepSeek);
    parser.push(text, true).unwrap();
    assert_eq!(args(&parser.calls[0]), json!({"city":"a</parameter></invoke>b"}));
    let mut parser = text::ToolText::new(tools.clone(), vision::Kind::DeepSeek);
    assert!(parser.push("<｜DSML｜ calls>\n<invoke name=\"get_weather\">\nParis", false).is_err());
}

#[test]
fn glm_tool_calls_across_every_boundary() {
    let tools = json!([{"type":"function","function":{"name":"read_file","parameters":{"properties":{"path":{"type":"string"},"lines":{"type":"integer"},"opts":{"type":"object"}}}}},
                       {"type":"function","function":{"name":"bash","parameters":{"properties":{"command":{"type":"string"}}}}},
                       {"type":"function","function":{"name":"list","parameters":{"properties":{}}}}]);
    let tools = tools.as_array().unwrap();
    let args = |call: &Value| serde_json::from_str::<Value>(call["function"]["arguments"].as_str().unwrap()).unwrap();
    // as the template writes calls, and with GLM 4.5's newlines between the tags
    let texts = [
        "Let me look.<tool_call>read_file<arg_key>path</arg_key><arg_value>src/a b.py</arg_value><arg_key>lines</arg_key><arg_value>12</arg_value><arg_key>opts</arg_key><arg_value>{\"deep\": [1, true]}</arg_value></tool_call><tool_call>bash<arg_key>command</arg_key><arg_value>echo \"x\" </arg_value></tool_call><tool_call>list</tool_call>",
        "Let me look.<tool_call>read_file\n<arg_key>path</arg_key>\n<arg_value>src/a b.py</arg_value>\n<arg_key>lines</arg_key>\n<arg_value>12</arg_value>\n<arg_key>opts</arg_key>\n<arg_value>{\"deep\": [1, true]}</arg_value>\n</tool_call><tool_call>bash\n<arg_key>command</arg_key>\n<arg_value>echo \"x\" </arg_value>\n</tool_call><tool_call>list\n</tool_call>",
    ];
    for text in texts {
        for split in text.char_indices().map(|(i, _)| i) {
            let mut parser = text::ToolText::new(tools.clone(), vision::Kind::Glm);
            let (a, _) = parser.push(&text[..split], false).unwrap();
            let (b, _) = parser.push(&text[split..], true).unwrap();
            assert_eq!(a + &b, "Let me look.");
            assert_eq!(parser.calls.len(), 3);
            assert_eq!(args(&parser.calls[0]), json!({"path":"src/a b.py","lines":12,"opts":{"deep":[1,true]}}));
            assert_eq!(args(&parser.calls[1]), json!({"command":"echo \"x\" "}));
            assert_eq!(parser.calls[2]["function"], json!({"name":"list","arguments":"{}"}));
        }
    }
    // without tools the tags are text; an unknown tool fails once complete, naming it; a call that never ends fails
    let mut parser = text::ToolText::new(Vec::new(), vision::Kind::Glm);
    assert_eq!(parser.push(texts[0], true).unwrap().0, texts[0]);
    let call = "<tool_call>screenshot<arg_key>tab</arg_key><arg_value>esc</arg_value></tool_call>";
    let mut parser = text::ToolText::new(tools.clone(), vision::Kind::Glm);
    for c in call.chars().take(call.len() - 1) {
        parser.push(&c.to_string(), false).unwrap();
    }
    assert_eq!(parser.push(">", false).unwrap_err().message, "Model emitted an unknown tool: screenshot");
    let mut parser = text::ToolText::new(tools.clone(), vision::Kind::Glm);
    assert!(parser.push("<tool_call>bash<arg_key>command</arg_key><arg_value>ls", true).is_err());
    // a repeated key, or a value that is not its type's JSON, fails
    let mut parser = text::ToolText::new(tools.clone(), vision::Kind::Glm);
    assert!(parser.push("<tool_call>bash<arg_key>command</arg_key><arg_value>a</arg_value><arg_key>command</arg_key><arg_value>b</arg_value></tool_call>", true).is_err());
    let mut parser = text::ToolText::new(tools.clone(), vision::Kind::Glm);
    assert!(parser.push("<tool_call>read_file<arg_key>lines</arg_key><arg_value>twelve</arg_value></tool_call>", true).is_err());
    // cut by the output limit inside a call: its arguments so far (finish_reason length)
    let mut parser = text::ToolText::new(tools.clone(), vision::Kind::Glm);
    parser.finish("<tool_call>bash<arg_key>command</arg_key><arg_value>echo hi</arg_va", true).unwrap();
    assert_eq!(parser.calls[0]["function"]["arguments"], r#"{"command":"echo hi"#);
}

#[test]
fn glm_streamed_arguments() {
    let tools = json!([{"type":"function","function":{"name":"write","parameters":{"properties":{"path":{"type":"string"},"content":{"type":"string"},"mode":{"type":["integer","null"]},"flag":{"anyOf":[{"type":"boolean"},{"type":"null"}]}}}}}]);
    let content = "<html>\n日本語 🛠️ \"q\" \\p </arg_value> x <arg_key> y\n</html>\n";
    let call = format!("<tool_call>write<arg_key>path</arg_key><arg_value>a.html</arg_value><arg_key>content</arg_key><arg_value>{content}</arg_value><arg_key>mode</arg_key><arg_value>420</arg_value><arg_key>flag</arg_key><arg_value>true</arg_value></tool_call>");
    let input = format!("Writing.\n{call}{call}");
    let chars = input.chars().collect::<Vec<_>>();
    for size in [1, 2, 7, 31, chars.len()] {
        let mut parser = text::ToolText::new(tools.as_array().unwrap().clone(), vision::Kind::Glm);
        let mut calls = Vec::<Value>::new();
        let mut pieces = vec![0; 2];
        for chunk in chars.chunks(size) {
            let (_, deltas) = parser.push(&chunk.iter().collect::<String>(), false).unwrap();
            for mut delta in deltas {
                let index = delta["index"].as_u64().unwrap() as usize;
                pieces[index] += 1;
                if index == calls.len() {
                    delta.as_object_mut().unwrap().remove("index");
                    calls.push(delta);
                } else {
                    assert!(delta.get("id").is_none());
                    let combined = calls[index]["function"]["arguments"].as_str().unwrap().to_owned()
                        + delta["function"]["arguments"].as_str().unwrap();
                    calls[index]["function"]["arguments"] = json!(combined);
                }
            }
        }
        parser.finish("", false).unwrap();
        assert_eq!(calls, parser.calls);
        assert_eq!(parser.content, "Writing.\n");
        for call in &calls {
            let args = serde_json::from_str::<Value>(call["function"]["arguments"].as_str().unwrap()).unwrap();
            assert_eq!(args, json!({"path":"a.html","content":content,"mode":420,"flag":true}));
        }
        if size == 1 {
            assert!(pieces.iter().all(|n| *n > 10), "{pieces:?}");
        }
    }
}

// Inkling's turn through Blocks::route and ToolText as the chat handler runs them: the reasoning, the parser, the
// streamed tool-call deltas
fn inkling_turn(chunks: &[&str], tools: &Value, truncated: bool) -> api::Result<(String, text::ToolText, Vec<Value>)> {
    let mut blocks = text::Blocks::default();
    let mut parser = text::ToolText::new(tools.as_array().unwrap().clone(), vision::Kind::Inkling);
    let (mut reasoning, mut deltas) = (String::new(), Vec::new());
    for chunk in chunks {
        let (r, content) = blocks.route(chunk, false);
        reasoning += &r;
        deltas.extend(parser.push(&content, false)?.1);
    }
    let (r, content) = blocks.route("", true);
    reasoning += &r;
    deltas.extend(parser.finish(&content, truncated)?.1);
    Ok((reasoning, parser, deltas))
}

#[test]
fn inkling_blocks_across_every_boundary() {
    let tools = json!([{"type":"function","function":{"name":"get_weather","parameters":{"properties":{"city":{"type":"string"},"days":{"type":"integer"}}}}}]);
    let turn = "<|message_model|><|content_thinking|>Paris, two days.\n<|end_message|><|message_model|><|content_text|>Checking <b>now</b>.<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\",\"days\":2}}<|end_message|>";
    for split in turn.char_indices().map(|(i, _)| i) {
        let (reasoning, parser, _) = inkling_turn(&[&turn[..split], &turn[split..]], &tools, false).unwrap();
        assert_eq!(reasoning, "Paris, two days.\n");
        assert_eq!(parser.content, "Checking <b>now</b>.");
        assert_eq!(parser.calls.len(), 1);
        assert_eq!(parser.calls[0]["function"]["name"], "get_weather");
        assert_eq!(parser.calls[0]["function"]["arguments"], r#"{"city":"Paris","days":2}"#);
    }
    // an answer alone, with or without tools; other special tokens between blocks are dropped; text without a header
    // is content
    for tools in [json!([]), tools.clone()] {
        let pieces = ["<|message_model|>", "<|content_text|>", "Paris", ".", "<|end_message|>", "<|endoftext|>"];
        let (reasoning, parser, _) = inkling_turn(&pieces, &tools, false).unwrap();
        assert_eq!((reasoning.as_str(), parser.content.as_str()), ("", "Paris."));
    }
    let (_, parser, _) = inkling_turn(&["Hello", " there."], &tools, false).unwrap();
    assert_eq!(parser.content, "Hello there.");
    // cut by the output limit: in its thinking, in a call (finish_reason length) or not (an error)
    let (reasoning, parser, _) = inkling_turn(&["<|message_model|><|content_thinking|>Hmm, <|end"], &tools, true).unwrap();
    assert_eq!((reasoning.as_str(), parser.content.as_str()), ("Hmm, <|end", ""));
    let cut = "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Par";
    let (_, parser, _) = inkling_turn(&[cut], &tools, true).unwrap();
    assert_eq!(parser.calls[0]["function"]["arguments"], r#"{"city":"Par"#);
    assert!(inkling_turn(&[cut], &tools, false).is_err());
    // an unknown tool fails, also without tools: its tags are special tokens
    let call = "<|message_model|>get_time<|content_invoke_tool_json|>{\"name\":\"get_time\",\"args\":{}}<|end_message|>";
    assert_eq!(inkling_turn(&[call], &tools, false).err().unwrap().message, "Model emitted an unknown tool: get_time");
    assert!(inkling_turn(&[call], &json!([]), false).is_err());
}

#[test]
fn inkling_streamed_arguments() {
    let tools = json!([{"type":"function","function":{"name":"write","parameters":{"properties":{"path":{"type":"string"},"content":{"type":"string"},"mode":{"type":"integer"}}}}}]);
    let args = json!({"content":"<html>\n日本語 🛠️ \"q\" \\p <|end_mes </html>\n","mode":420,"path":"a.html"});
    let call = format!("<|message_model|>write<|content_invoke_tool_json|>{}<|end_message|>", json!({"name":"write","args":args}));
    let input = format!("<|message_model|><|content_thinking|>Two files.<|end_message|><|message_model|><|content_text|>Writing.<|end_message|>{call}{call}");
    let chars = input.chars().collect::<Vec<_>>();
    for size in [1, 2, 7, 31, chars.len()] {
        let chunks = chars.chunks(size).map(|c| c.iter().collect::<String>()).collect::<Vec<_>>();
        let (reasoning, parser, deltas) = inkling_turn(&chunks.iter().map(String::as_str).collect::<Vec<_>>(), &tools, false).unwrap();
        let mut calls = Vec::<Value>::new();
        let mut pieces = vec![0; 2];
        for mut delta in deltas {
            let index = delta["index"].as_u64().unwrap() as usize;
            pieces[index] += 1;
            if index == calls.len() {
                delta.as_object_mut().unwrap().remove("index");
                calls.push(delta);
            } else {
                assert!(delta.get("id").is_none());
                let combined = calls[index]["function"]["arguments"].as_str().unwrap().to_owned()
                    + delta["function"]["arguments"].as_str().unwrap();
                calls[index]["function"]["arguments"] = json!(combined);
            }
        }
        assert_eq!(calls, parser.calls);
        assert_eq!((reasoning.as_str(), parser.content.as_str()), ("Two files.", "Writing."));
        for call in &calls {
            assert_eq!(serde_json::from_str::<Value>(call["function"]["arguments"].as_str().unwrap()).unwrap(), args);
        }
        if size == 1 {
            assert!(pieces.iter().all(|n| *n > 10), "{pieces:?}");
        }
    }
}

// Inkling's template writes an assistant turn as the parser reads it back, and the effort as asked (none: 0)
#[test]
fn inkling_template_round_trip() {
    let packages = std::fs::read_dir(crate::paths::default_models())
        .map(|d| d.filter_map(|e| e.ok().map(|e| e.path())).collect::<Vec<_>>())
        .unwrap_or_default();
    for path in packages.into_iter().filter(|p| p.to_string_lossy().ends_with(".flashbang.zip")) {
        let tokens = tokenizer::Tokens::load(&path).unwrap();
        if tokens.kind != vision::Kind::Inkling {
            continue;
        }
        let tools = json!([{"type":"function","function":{"name":"get_weather","parameters":{"properties":{"city":{"type":"string"},"days":{"type":"integer"}}}}}]);
        let user = json!({"role":"user","content":"Weather in Paris?"});
        for (effort, level) in [(json!("none"), "0"), (json!(0.5), "0.5"), (json!(null), "0.9")] {
            let options = json!({"tools":tools,"reasoning_effort":effort}).as_object().unwrap().clone();
            let prompt = tokens.render(json!([user]), options.clone()).unwrap();
            assert!(prompt.ends_with(&format!("Thinking effort level: {level}<|end_message|><|message_user|><|content_text|>Weather in Paris?<|end_message|>")), "{prompt}");
            let turn = json!({"role":"assistant","reasoning_content":"Paris.","content":"Checking.",
                "tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":{"days":2,"city":"Paris"}}}]});
            let history = tokens.render(json!([user, turn]), options).unwrap();
            let reply = history.strip_prefix(&prompt).unwrap().strip_suffix("<|content_model_end_sampling|>").unwrap();
            let (reasoning, parser, _) = inkling_turn(&[reply], &tools, false).unwrap();
            assert_eq!((reasoning.as_str(), parser.content.as_str()), ("Paris.", "Checking."));
            assert_eq!(parser.calls[0]["function"]["arguments"], r#"{"city":"Paris","days":2}"#);
        }
    }
}

// Qwen4's template (installed packages, or QWEN4_TEMPLATE_DIR: a folder with its tokenizer.json, generation_config.json
// and chat_template.jinja): it renders every effort the API takes, its compact turn reads back through the parser, also
// one its reasoning budget closed
#[test]
fn qwen4_template_round_trip() {
    let mut paths = std::fs::read_dir(crate::paths::default_models())
        .map(|d| d.filter_map(|e| e.ok().map(|e| e.path())).collect::<Vec<_>>())
        .unwrap_or_default();
    paths.retain(|p| p.to_string_lossy().ends_with(".flashbang.zip"));
    let dir = std::env::var_os("QWEN4_TEMPLATE_DIR").map(|d| std::path::PathBuf::from(d).join("x.manifest.txt"));
    paths.extend(dir.clone());
    for path in paths {
        let tokens = std::sync::Arc::new(tokenizer::Tokens::load(&path).unwrap());
        assert!(tokens.kind == vision::Kind::Qwen4 || Some(&path) != dir.as_ref());
        if tokens.kind != vision::Kind::Qwen4 {
            continue;
        }
        let user = json!({"role":"user","content":"Weather in Paris?"});
        for effort in [None, Some("none"), Some("minimal"), Some("low"), Some("medium"), Some("high"), Some("xhigh"), Some("off")] {
            for thinking in [None, Some(true), Some(false)] {
                let mut req = json!({"messages":[user]});
                if let Some(e) = effort {
                    req["reasoning_effort"] = json!(e);
                }
                if let Some(t) = thinking {
                    req["enable_thinking"] = json!(t);
                }
                let options = api::chat_options(&req, tokens.kind).unwrap();
                let prompt = tokens.render(options.messages, options.template).unwrap();
                let level = match effort {
                    None if thinking == Some(false) => "off",
                    None => "high",
                    Some("none" | "minimal") => "off",
                    Some("medium") => "high",
                    Some(e) => e,
                };
                assert!(prompt.starts_with(&format!("<|im_start|>system\nReasoning effort is set to {level}.<|im_end|>\n")), "{prompt}");
                let end = if level == "off" { "<think></think>" } else { "<think>" };
                assert!(prompt.ends_with(&format!("<|im_start|>assistant\n{end}")), "{prompt}");
                assert_eq!(tokenizer::Tokens::opens_thinking(&prompt), level != "off");
            }
        }
        // a turn as the template writes it (an answer before the call, or none), one the budget closed, split anywhere
        let tools = json!([{"type":"function","function":{"name":"get_weather","parameters":{"properties":{"city":{"type":"string"},"days":{"type":"integer"}}}}}]);
        let call = json!([{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":{"city":"Paris","days":2}}}]);
        let options = json!({"tools":tools,"add_generation_prompt":false}).as_object().unwrap().clone();
        let prompt = tokens.render(json!([user]), json!({"tools":tools}).as_object().unwrap().clone()).unwrap();
        let close = api::thinking_close(true, tokens.kind);
        let closed = format!("Hmm.{close}Checking.");
        for content in ["Checking.", ""] {
            let turn = json!({"role":"assistant","reasoning_content":"Paris.","content":content,"tool_calls":call});
            let history = tokens.render(json!([user, turn]), options.clone()).unwrap();
            let reply = history.strip_prefix(&prompt).unwrap().strip_suffix("<|im_end|>\n").unwrap();
            assert_eq!(reply, format!("Paris.</think>{content}{}", &reply[reply.find("<tool_call>").unwrap()..]));
            for (text, reasoning) in [(reply, "Paris."), (closed.as_str(), &closed[..closed.find("</think>").unwrap()])] {
                for split in text.char_indices().map(|(i, _)| i) {
                    let mut detok = text::Detokenizer::new(tokens.clone(), true);
                    let mut parser = text::ToolText::new(tools.as_array().unwrap().clone(), tokens.kind);
                    let (r, c) = detok.route(&text[..split], false);
                    parser.push(&c, false).unwrap();
                    let (rest, c) = detok.route(&text[split..], true);
                    parser.finish(&c, false).unwrap();
                    assert_eq!(r + &rest, reasoning);
                    assert_eq!(parser.content, if text == reply { content } else { "Checking." });
                    assert_eq!(parser.calls.len(), usize::from(text == reply));
                }
            }
        }
        let end = tokens.tokenizer.token_to_id("</think>").unwrap();
        assert_eq!(tokens.encode(&close).unwrap().last(), Some(&end));
    }
}

// GLM's template (installed packages, or GLM_TEMPLATE_DIR: a folder with its tokenizer.json, generation_config.json and
// chat_template.jinja): its tokens, every effort the API takes as its low, high or max, earlier turns' reasoning as
// clear_thinking says, an image's one pad, and its turn read back through the parser, also one its budget closed
#[test]
fn glm_template_round_trip() {
    let mut paths = std::fs::read_dir(crate::paths::default_models())
        .map(|d| d.filter_map(|e| e.ok().map(|e| e.path())).collect::<Vec<_>>())
        .unwrap_or_default();
    paths.retain(|p| p.to_string_lossy().ends_with(".flashbang.zip"));
    let dir = std::env::var_os("GLM_TEMPLATE_DIR").map(|d| std::path::PathBuf::from(d).join("x.manifest.txt"));
    paths.extend(dir.clone());
    for path in paths {
        let tokens = std::sync::Arc::new(tokenizer::Tokens::load(&path).unwrap());
        assert!(tokens.kind == vision::Kind::Glm || Some(&path) != dir.as_ref());
        if tokens.kind != vision::Kind::Glm {
            continue;
        }
        let id = |t| tokens.tokenizer.token_to_id(t).unwrap();
        assert_eq!([id("<think>"), id("</think>"), id("<|image|>")], [154841, 154842, vision::GLM_IMAGE]);
        assert_eq!(tokens.eos.iter().copied().collect::<Vec<_>>(), [154820, 154827, 154829]);
        let user = json!({"role":"user","content":"Weather in Paris?"});
        let chat = |req: Value| {
            let options = api::chat_options(&req, tokens.kind).unwrap();
            tokens.render(options.messages, options.template).unwrap()
        };
        for effort in [None, Some("none"), Some("minimal"), Some("low"), Some("medium"), Some("high"), Some("xhigh"), Some("max")] {
            for thinking in [None, Some(true), Some(false)] {
                let mut req = json!({"messages":[user]});
                if let Some(e) = effort {
                    req["reasoning_effort"] = json!(e);
                }
                if let Some(t) = thinking {
                    req["enable_thinking"] = json!(t);
                }
                let level = match effort {
                    None if thinking == Some(false) => "Low",
                    None | Some("xhigh" | "max") => "Max",
                    Some("medium" | "high") => "High",
                    Some(_) => "Low",
                };
                let prompt = chat(req);
                assert_eq!(prompt, format!("[gMASK]<sop><|system|>Reasoning Effort: {level}<|user|>Weather in Paris?<|assistant|><think>"));
                assert!(tokenizer::Tokens::opens_thinking(&prompt));
            }
        }
        // an earlier turn's reasoning is dropped unless the client keeps it; the current one's tool loop keeps its own
        let turn = json!({"role":"assistant","reasoning_content":"Sunny.","content":"It is sunny."});
        let again = json!({"role":"user","content":"And tomorrow?"});
        let prompt = chat(json!({"messages":[user, turn, again]}));
        assert!(prompt.contains("<|assistant|><think></think>It is sunny.<|user|>And tomorrow?"), "{prompt}");
        let prompt = chat(json!({"messages":[user, turn, again],"chat_template_kwargs":{"clear_thinking":false}}));
        assert!(prompt.contains("<|assistant|><think>Sunny.</think>It is sunny.<|user|>"), "{prompt}");
        let tools = json!([{"type":"function","function":{"name":"get_weather","parameters":{"properties":{"city":{"type":"string"},"days":{"type":"integer"},"units":{"type":"object"}}}}}]);
        let call = |id: &str, city: &str| json!({"id":id,"type":"function","function":{"name":"get_weather","arguments":{"city":city,"days":2,"units":{"t":"°C"}}}});
        let looped = json!({"role":"assistant","reasoning_content":"Paris.","content":"","tool_calls":[call("call_1", "Paris")]});
        let result = json!({"role":"tool","tool_call_id":"call_1","content":"Sunny."});
        let prompt = chat(json!({"messages":[user, looped, result],"tools":tools}));
        assert!(prompt.ends_with("<|user|>Weather in Paris?<|assistant|><think>Paris.</think><tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value><arg_key>days</arg_key><arg_value>2</arg_value><arg_key>units</arg_key><arg_value>{\"t\": \"°C\"}</arg_value></tool_call><|observation|><tool_response>Sunny.</tool_response><|assistant|><think>"), "{prompt}");
        assert!(prompt.contains("\"name\": \"get_weather\""));
        // the cache point: the generation prompt's <|assistant|>
        let long = json!({"role":"user","content":"Remember this. ".repeat(300)});
        let ids = tokens.encode(&chat(json!({"messages":[long]}))).unwrap();
        assert_eq!(tokens.chat_keeps(&ids), [ids.len() as u32 - 2, ids.len() as u32]);
        // an image is one pad, between its begin and end tokens
        let picture = json!({"role":"user","content":[{"type":"image_url","image_url":{"url":"data:,"}},{"type":"text","text":"What is it?"}]});
        let ids = tokens.encode(&chat(json!({"messages":[picture]}))).unwrap();
        let at = ids.iter().position(|&n| n == vision::GLM_IMAGE).unwrap();
        assert_eq!((ids[at - 1], ids[at + 1]), (id("<|begin_of_image|>"), id("<|end_of_image|>")));
        assert_eq!(ids.iter().filter(|&&n| n == vision::GLM_IMAGE).count(), 1);
        // a turn as the template writes it (an answer before the calls, or none), one the budget closed, split anywhere
        let options = json!({"tools":tools,"add_generation_prompt":false}).as_object().unwrap().clone();
        let prompt = tokens.render(json!([user]), json!({"tools":tools}).as_object().unwrap().clone()).unwrap();
        let close = api::thinking_close(true, tokens.kind);
        let closed = format!("Hmm.{close}Checking.");
        for content in ["Checking.", ""] {
            let turn = json!({"role":"assistant","reasoning_content":"Paris.","content":content,"tool_calls":[call("call_1", "Paris"), call("call_2", "Lyon")]});
            let reply = tokens.render(json!([user, turn]), options.clone()).unwrap().strip_prefix(&prompt).unwrap().to_owned();
            assert_eq!(&reply[..reply.find("<tool_call>").unwrap()], format!("Paris.</think>{content}"));
            for (text, reasoning) in [(reply.as_str(), "Paris."), (closed.as_str(), &closed[..closed.find("</think>").unwrap()])] {
                for split in text.char_indices().map(|(i, _)| i) {
                    let mut detok = text::Detokenizer::new(tokens.clone(), true);
                    let mut parser = text::ToolText::new(tools.as_array().unwrap().clone(), tokens.kind);
                    let (r, c) = detok.route(&text[..split], false);
                    parser.push(&c, false).unwrap();
                    let (rest, c) = detok.route(&text[split..], true);
                    parser.finish(&c, false).unwrap();
                    assert_eq!(r + &rest, reasoning);
                    assert_eq!(parser.content, if text == reply { content } else { "Checking." });
                    assert_eq!(parser.calls.len(), if text == reply { 2 } else { 0 });
                    for (call, city) in parser.calls.iter().zip(["Paris", "Lyon"]) {
                        let args = serde_json::from_str::<Value>(call["function"]["arguments"].as_str().unwrap()).unwrap();
                        assert_eq!(args, json!({"city":city,"days":2,"units":{"t":"°C"}}));
                    }
                }
            }
        }
        assert_eq!(tokens.encode(&close).unwrap().last(), Some(&id("</think>")));
    }
}

// text as Mistral's Detokenizer decodes it: its control tokens' names as their marks
fn mistral_marked(text: &str) -> String {
    text::MISTRAL_MARKS.iter().fold(text.to_owned(), |t, (_, mark, name)| t.replace(name, &mark.to_string()))
}

// Mistral's turn through Marks::route and ToolText as the chat handler runs them: the reasoning, the parser, the streamed
// tool-call deltas
fn mistral_turn(chunks: &[&str], tools: &Value, truncated: bool) -> api::Result<(String, text::ToolText, Vec<Value>)> {
    let mut marks = text::Marks::default();
    let mut parser = text::ToolText::new(tools.as_array().unwrap().clone(), vision::Kind::Mistral);
    let (mut reasoning, mut deltas) = (String::new(), Vec::new());
    for chunk in chunks {
        let (r, content) = marks.route(chunk);
        reasoning += &r;
        deltas.extend(parser.push(&content, false)?.1);
    }
    deltas.extend(parser.finish("", truncated)?.1);
    Ok((reasoning, parser, deltas))
}

#[test]
fn mistral_turns_across_every_boundary() {
    let tools = json!([{"type":"function","function":{"name":"get_weather","parameters":{"properties":{"city":{"type":"string"},"days":{"type":"integer"}}}}}]);
    let turn = mistral_marked("[THINK]Paris, two days.\n[/THINK]Checking <b>now</b>.\n\n[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\", \"days\": 2}[TOOL_CALLS] get_weather [ARGS] {\"city\": \"Lyon\", \"days\": 1}\n");
    for split in turn.char_indices().map(|(i, _)| i) {
        let (reasoning, parser, _) = mistral_turn(&[&turn[..split], &turn[split..]], &tools, false).unwrap();
        assert_eq!((reasoning.as_str(), parser.content.as_str()), ("Paris, two days.", "Checking <b>now</b>."));
        let calls = parser.calls.iter().map(|c| [&c["function"]["name"], &c["function"]["arguments"]]).collect::<Vec<_>>();
        assert_eq!(calls, [[&json!("get_weather"), &json!(r#"{"city": "Paris", "days": 2}"#)], [&json!("get_weather"), &json!(r#"{"city": "Lyon", "days": 1}"#)]]);
    }
    // an answer alone, with or without tools; the names typed as text are text; a repeated [THINK] and a stray [/THINK]
    // are ignored, and [ARGS] outside a call
    for tools in [json!([]), tools.clone()] {
        let (reasoning, parser, _) = mistral_turn(&[&mistral_marked("[THINK]Hmm. [/THINK]Paris.")], &tools, false).unwrap();
        assert_eq!((reasoning.as_str(), parser.content.as_str()), ("Hmm.", "Paris."));
    }
    let typed = "Write [THINK] and [TOOL_CALLS]x[ARGS]{} as text.";
    let (reasoning, parser, _) = mistral_turn(&[typed], &tools, false).unwrap();
    assert_eq!((reasoning.as_str(), parser.content.as_str(), parser.calls.len()), ("", typed, 0));
    let (reasoning, parser, _) = mistral_turn(&[&mistral_marked("[THINK]a[THINK] b[/THINK]c[/THINK]d[ARGS]")], &tools, false).unwrap();
    assert_eq!((reasoning.as_str(), parser.content.as_str()), ("a b", "cd"));
    // [TOOL_CALLS] ends the reasoning; a { ends a name without [ARGS]
    let (reasoning, parser, _) = mistral_turn(&[&mistral_marked("[THINK]Plan.[TOOL_CALLS]get_weather{\"city\":\"Paris\"}")], &tools, false).unwrap();
    assert_eq!((reasoning.as_str(), parser.content.as_str()), ("Plan.", ""));
    assert_eq!(parser.calls[0]["function"]["arguments"], r#"{"city":"Paris"}"#);
    // cut by the output limit: in its reasoning, in a call (finish_reason length) or not (an error)
    let (reasoning, parser, _) = mistral_turn(&[&mistral_marked("[THINK]Hmm, ")], &tools, true).unwrap();
    assert_eq!((reasoning.as_str(), parser.content.as_str()), ("Hmm,", ""));
    let cut = mistral_marked("[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Par");
    let (_, parser, _) = mistral_turn(&[&cut], &tools, true).unwrap();
    assert_eq!(parser.calls[0]["function"]["arguments"], r#"{"city": "Par"#);
    assert!(mistral_turn(&[&cut], &tools, false).is_err());
    assert!(mistral_turn(&[&mistral_marked("[TOOL_CALLS]get_weather")], &tools, false).is_err());
    // an unknown tool fails, also without tools: its tags are special tokens; arguments that are not an object fail
    let call = mistral_marked("[TOOL_CALLS]get_time[ARGS]{}");
    assert_eq!(mistral_turn(&[&call], &tools, false).err().unwrap().message, "Model emitted an unknown tool: get_time");
    assert!(mistral_turn(&[&call], &json!([]), false).is_err());
    assert!(mistral_turn(&[&mistral_marked("[TOOL_CALLS]get_weather[ARGS][1]")], &tools, false).is_err());
}

#[test]
fn mistral_streamed_arguments() {
    let tools = json!([{"type":"function","function":{"name":"write","parameters":{"properties":{"path":{"type":"string"},"content":{"type":"string"},"mode":{"type":"integer"}}}}}]);
    let args = json!({"content":"<html>\n日本語 🛠️ \"q\" \\p [ARGS] { [TOOL_CALLS]</html>\n","mode":420,"path":"a.html"});
    let [think, end, calls, at] = text::MISTRAL_MARKS.map(|(_, mark, _)| mark);
    let call = format!("{calls}write{at}{args}");
    let input = format!("{think}Two files.{end}Writing.{call}{call}");
    let chars = input.chars().collect::<Vec<_>>();
    for size in [1, 2, 7, 31, chars.len()] {
        let chunks = chars.chunks(size).map(|c| c.iter().collect::<String>()).collect::<Vec<_>>();
        let (reasoning, parser, deltas) = mistral_turn(&chunks.iter().map(String::as_str).collect::<Vec<_>>(), &tools, false).unwrap();
        let mut calls = Vec::<Value>::new();
        let mut pieces = vec![0; 2];
        for mut delta in deltas {
            let index = delta["index"].as_u64().unwrap() as usize;
            pieces[index] += 1;
            if index == calls.len() {
                delta.as_object_mut().unwrap().remove("index");
                calls.push(delta);
            } else {
                assert!(delta.get("id").is_none());
                let combined = calls[index]["function"]["arguments"].as_str().unwrap().to_owned()
                    + delta["function"]["arguments"].as_str().unwrap();
                calls[index]["function"]["arguments"] = json!(combined);
            }
        }
        assert_eq!(calls, parser.calls);
        assert_eq!((reasoning.as_str(), parser.content.as_str()), ("Two files.", "Writing."));
        for call in &calls {
            assert_eq!(serde_json::from_str::<Value>(call["function"]["arguments"].as_str().unwrap()).unwrap(), args);
        }
        if size == 1 {
            assert!(pieces.iter().all(|n| *n > 10), "{pieces:?}");
        }
    }
}

// Mistral 5's template (installed packages, or M5N_TEMPLATE_DIR: a folder with its tokenizer.json, generation_config.json
// and chat_template.jinja): its kind and tokens, the spec's prompts (C6 A, B), every effort the API takes as its low, high
// or max, system messages where they stand, an image's one pad, tool results in their calls' order (as
// vision::mistral_order), the cache point, and its turn read back token by token through the marks, also one its budget
// closed
#[test]
fn mistral_template_round_trip() {
    let mut paths = std::fs::read_dir(crate::paths::default_models())
        .map(|d| d.filter_map(|e| e.ok().map(|e| e.path())).collect::<Vec<_>>())
        .unwrap_or_default();
    paths.retain(|p| p.to_string_lossy().ends_with(".flashbang.zip"));
    let dir = std::env::var_os("M5N_TEMPLATE_DIR").map(|d| std::path::PathBuf::from(d).join("x.manifest.txt"));
    paths.extend(dir.clone());
    for path in paths {
        let tokens = std::sync::Arc::new(tokenizer::Tokens::load(&path).unwrap());
        assert!(tokens.kind == vision::Kind::Mistral || Some(&path) != dir.as_ref());
        if tokens.kind != vision::Kind::Mistral {
            continue;
        }
        let id = |t| tokens.tokenizer.token_to_id(t).unwrap();
        assert_eq!(["<s>", "</s>", "[INST]", "[IMG]", "[IMG_BREAK]", "[IMG_END]"].map(id), [1, 2, 3, vision::MISTRAL_IMAGE, 12, 13]);
        for (n, _, name) in text::MISTRAL_MARKS {
            assert_eq!(id(name), n);
        }
        assert_eq!(tokens.eos.iter().copied().collect::<Vec<_>>(), [2]);
        let chat = |req: Value| {
            let options = api::chat_options(&req, tokens.kind).unwrap();
            tokens.render(options.messages, options.template).unwrap()
        };
        let a = chat(json!({"messages":[{"role":"system","content":"You are a helpful assistant."},{"role":"user","content":"Hello!"}]}));
        assert_eq!(tokens.encode(&a).unwrap(), [1, 17, 8683, 1907, 1263, 30469, 23605, 1046, 18, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 21424, 1033, 4]);
        let b = chat(json!({"messages":[{"role":"user","content":"Hello!"}],"reasoning_effort":"max"}));
        assert_eq!(tokens.encode(&b).unwrap(), [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 5332, 23665, 37, 3, 21424, 1033, 4]);
        let user = json!({"role":"user","content":"Weather in Paris?"});
        for effort in [None, Some("none"), Some("minimal"), Some("low"), Some("medium"), Some("high"), Some("xhigh"), Some("max")] {
            for thinking in [None, Some(true), Some(false)] {
                let mut req = json!({"messages":[user]});
                if let Some(e) = effort {
                    req["reasoning_effort"] = json!(e);
                }
                if let Some(t) = thinking {
                    req["enable_thinking"] = json!(t);
                }
                let level = match effort {
                    None if thinking == Some(false) => "low",
                    None | Some("medium" | "high") => "high",
                    Some("xhigh" | "max") => "max",
                    Some(_) => "low",
                };
                let prompt = chat(req);
                assert_eq!(prompt, format!("<s>[MODEL_SETTINGS]{{\"reasoning_effort\": \"{level}\"}}[/MODEL_SETTINGS][INST]Weather in Paris?[/INST]"));
                assert!(!tokenizer::Tokens::opens_thinking(&prompt));
            }
        }
        let prompt = chat(json!({"messages":[{"role":"system","content":"A."},user,{"role":"developer","content":"B."},{"role":"user","content":"v"}]}));
        assert!(prompt.starts_with("<s>[SYSTEM_PROMPT]A.[/SYSTEM_PROMPT][MODEL_SETTINGS]"), "{prompt}");
        assert!(prompt.ends_with("[/INST][SYSTEM_PROMPT]B.[/SYSTEM_PROMPT][INST]v[/INST]"), "{prompt}");
        // an image is one pad (expanded by the chat handler to its block); the Chat page's images come first
        let picture = json!({"role":"user","content":[{"type":"image_url","image_url":{"url":"data:,"}},{"type":"text","text":"What is it?"}]});
        let ids = tokens.encode(&chat(json!({"messages":[picture]}))).unwrap();
        let at = ids.iter().position(|&n| n == vision::MISTRAL_IMAGE).unwrap();
        assert_eq!((ids[at - 1], ids.iter().filter(|&&n| n == vision::MISTRAL_IMAGE).count()), (id("[INST]"), 1));
        // tool results in their calls' order, as pictures() takes their images
        let tools = json!([{"type":"function","function":{"name":"get_weather","parameters":{"properties":{"city":{"type":"string"},"days":{"type":"integer"}}}}}]);
        let call = |id: &str, city: &str| json!({"id":id,"type":"function","function":{"name":"get_weather","arguments":{"city":city,"days":2}}});
        let looped = json!([user, {"role":"assistant","content":"","tool_calls":[call("a", "Paris"), call("b", "Lyon")]},
                            {"role":"tool","tool_call_id":"b","content":"2"}, {"role":"tool","tool_call_id":"a","content":"1"}]);
        let prompt = chat(json!({"messages":looped,"tools":tools}));
        assert!(prompt.ends_with("[TOOL_RESULTS]1[/TOOL_RESULTS][TOOL_RESULTS]2[/TOOL_RESULTS]"), "{prompt}");
        let mut order = looped.as_array().unwrap().iter().collect::<Vec<_>>();
        vision::mistral_order(&mut order);
        assert_eq!([&order[2]["content"], &order[3]["content"]], ["1", "2"]);
        // the cache point: the last user message's [INST] (one near the start is none: the engine keeps the prompt's end)
        let long = json!({"role":"user","content":"Remember this. ".repeat(300)});
        assert!(tokens.chat_keeps(&tokens.encode(&chat(json!({"messages":[long]}))).unwrap()).is_empty());
        let ids = tokens.encode(&chat(json!({"messages":[long, {"role":"assistant","content":"Yes."}, user]}))).unwrap();
        let keep = tokens.chat_keeps(&ids);
        assert_eq!(keep[1] as usize, ids.len());
        assert_eq!(ids[keep[0] as usize..], tokens.encode("[INST]Weather in Paris?[/INST]").unwrap());
        // a turn as the template writes it (an answer before the calls, or none), and one its budget closed, read back
        // token by token
        let options = json!({"tools":tools,"add_generation_prompt":false}).as_object().unwrap().clone();
        let prompt = tokens.render(json!([user]), json!({"tools":tools}).as_object().unwrap().clone()).unwrap();
        let close = api::thinking_close(true, tokens.kind);
        let closed = format!("[THINK]Hmm.{close}Checking.");
        for content in ["Checking.", ""] {
            let turn = json!({"role":"assistant","reasoning_content":"Paris.","content":content,"tool_calls":[call("call_1", "Paris"), call("call_2", "Lyon")]});
            let history = tokens.render(json!([user, turn]), options.clone()).unwrap();
            let reply = history.strip_prefix(&prompt).unwrap().strip_suffix("</s>").unwrap().to_owned();
            assert_eq!(&reply[..reply.find("[TOOL_CALLS]").unwrap()], format!("[THINK]Paris.[/THINK]{content}"));
            for (text, reasoning) in [(reply.as_str(), "Paris."), (closed.as_str(), &closed[7..closed.find("[/THINK]").unwrap()])] {
                let mut detok = text::Detokenizer::new(tokens.clone(), false);
                let mut parser = text::ToolText::new(tools.as_array().unwrap().clone(), tokens.kind);
                for token in tokens.encode(text).unwrap() {
                    let piece = detok.decode(token);
                    let (_, c) = detok.route(&piece, false);
                    parser.push(&c, false).unwrap();
                }
                let piece = detok.flush();
                let (_, c) = detok.route(&piece, true);
                parser.finish(&c, false).unwrap();
                assert_eq!(detok.reasoning, reasoning);
                assert_eq!(parser.content, if text == reply { content } else { "Checking." });
                assert_eq!(parser.calls.len(), if text == reply { 2 } else { 0 });
                for (call, city) in parser.calls.iter().zip(["Paris", "Lyon"]) {
                    let args = serde_json::from_str::<Value>(call["function"]["arguments"].as_str().unwrap()).unwrap();
                    assert_eq!(args, json!({"city":city,"days":2}));
                }
            }
        }
        assert_eq!(tokens.encode(&close).unwrap().last(), Some(&id("[/THINK]")));
        // a completion's text keeps the names
        assert_eq!(text::Detokenizer::raw(tokens.clone()).decode(id("[THINK]")), "[THINK]");
    }
}

// Glimmer's turn through Recipients::route and ToolText as the chat handler runs them: the reasoning, the parser, the
// streamed tool-call deltas
fn glimmer_turn(chunks: &[&str], tools: &Value, truncated: bool) -> api::Result<(String, text::ToolText, Vec<Value>)> {
    let mut recipients = text::Recipients::default();
    let mut parser = text::ToolText::new(tools.as_array().unwrap().clone(), vision::Kind::Glimmer);
    let (mut reasoning, mut deltas) = (String::new(), Vec::new());
    for chunk in chunks {
        let (r, content) = recipients.route(chunk, false);
        reasoning += &r;
        deltas.extend(parser.push(&content, false)?.1);
    }
    let (r, content) = recipients.route("", true);
    reasoning += &r;
    deltas.extend(parser.finish(&content, truncated)?.1);
    Ok((reasoning, parser, deltas))
}

// a message to get_weather as Glimmer's template writes it, without its end
fn glimmer_call(city: &str, days: &str) -> String {
    format!("<|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">{city}</atem:parameter>\n<atem:parameter name=\"days\">{days}</atem:parameter>\n</atem:invoke>\n</atem:function_calls>")
}

#[test]
fn glimmer_turns_across_every_boundary() {
    let tools = json!([{"type":"function","function":{"name":"get_weather","parameters":{"properties":{"city":{"type":"string"},"days":{"type":"integer"}}}}}]);
    let args = |parser: &text::ToolText| {
        parser.calls.iter().map(|c| serde_json::from_str::<Value>(c["function"]["arguments"].as_str().unwrap()).unwrap()).collect::<Vec<_>>()
    };
    // reasoning, commentary, then two calls (the turn's <|eot|>, a stop token, is not text)
    let turn = format!(" to=self<|message|>Paris, two days.\n<|eom|><|start|>assistant to=commentary<|message|>Checking <b>now</b>.<|eom|>{}<|eom|>{}",
                       glimmer_call("Paris", "2"), glimmer_call("Lyon", "1"));
    for split in turn.char_indices().map(|(i, _)| i) {
        let (reasoning, parser, _) = glimmer_turn(&[&turn[..split], &turn[split..]], &tools, false).unwrap();
        assert_eq!((reasoning.as_str(), parser.content.as_str()), ("Paris, two days.\n", "Checking <b>now</b>."));
        assert_eq!(args(&parser), [json!({"city":"Paris","days":2}), json!({"city":"Lyon","days":1})]);
    }
    // an answer alone, with or without tools, to=user or to no one; each kind's messages joined by a blank line;
    // commentary between calls; text that is not a header is content
    for tools in [json!([]), tools.clone()] {
        let (reasoning, parser, _) = glimmer_turn(&[" to=self<|message|>Hmm.<|eom|><|start|>assistant to=user<|message|>Paris."], &tools, false).unwrap();
        assert_eq!((reasoning.as_str(), parser.content.as_str()), ("Hmm.", "Paris."));
    }
    let (_, parser, _) = glimmer_turn(&["<|message|>Paris."], &tools, false).unwrap();
    assert_eq!(parser.content, "Paris.");
    let joined = " to=self<|message|>A<|eom|><|start|>assistant to=commentary<|message|>B<|eom|><|start|>assistant to=self<|message|>C<|eom|><|start|>assistant to=user<|message|>D";
    let (reasoning, parser, _) = glimmer_turn(&[joined], &tools, false).unwrap();
    assert_eq!((reasoning.as_str(), parser.content.as_str()), ("A\n\nC", "B\n\nD"));
    let between = format!("{}<|eom|><|start|>assistant to=commentary<|message|>Now Lyon.<|eom|>{}", glimmer_call("Paris", "2"), glimmer_call("Lyon", "1"));
    let (_, parser, _) = glimmer_turn(&[&between], &tools, false).unwrap();
    assert_eq!((parser.content.as_str(), parser.calls.len()), ("Now Lyon.", 2));
    let (_, parser, _) = glimmer_turn(&["Hello", " there."], &tools, false).unwrap();
    assert_eq!(parser.content, "Hello there.");
    // a value that holds its end tag; a block without its </atem:function_calls>
    let odd = "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">a</atem:parameter> b</atem:parameter>\n</atem:invoke><|eom|>";
    let (_, parser, _) = glimmer_turn(&[odd], &tools, false).unwrap();
    assert_eq!(args(&parser), [json!({"city":"a</atem:parameter> b"})]);
    // cut by the output limit: in its reasoning, in a header, in a call (finish_reason length) or not (an error)
    let (reasoning, parser, _) = glimmer_turn(&[" to=self<|message|>Hmm, <|eo"], &tools, true).unwrap();
    assert_eq!((reasoning.as_str(), parser.content.as_str()), ("Hmm, <|eo", ""));
    let (reasoning, parser, _) = glimmer_turn(&[" to=self<|message|>Hmm.<|eom|><|start|>assistant to=us"], &tools, true).unwrap();
    assert_eq!((reasoning.as_str(), parser.content.as_str()), ("Hmm.", ""));
    let cut = "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Par";
    let (_, parser, _) = glimmer_turn(&[cut], &tools, true).unwrap();
    assert_eq!(parser.calls[0]["function"]["arguments"], r#"{"city":"Par"#);
    assert!(glimmer_turn(&[cut], &tools, false).is_err());
    // an unknown tool fails, also without tools (its header is special tokens), as does a message to a tool that is not
    // a call, and a value that is not its type's JSON
    let call = glimmer_call("Paris", "2").replace("get_weather", "get_time");
    assert_eq!(glimmer_turn(&[&call], &tools, false).err().unwrap().message, "Model emitted an unknown tool: get_time");
    assert!(glimmer_turn(&[&glimmer_call("Paris", "2")], &json!([]), false).is_err());
    assert!(glimmer_turn(&["<|start|>assistant to=get_weather<|message|>Paris, please."], &tools, false).is_err());
    assert!(glimmer_turn(&[&glimmer_call("Paris", "two")], &tools, false).is_err());
}

#[test]
fn glimmer_streamed_arguments() {
    let tools = json!([{"type":"function","function":{"name":"write","parameters":{"properties":{"path":{"type":"string"},"content":{"type":"string"},"mode":{"type":"integer"}}}}}]);
    let content = "<html>\n日本語 🛠️ \"q\" \\p </atem:parameter> x <atem:invoke name=\"y\">\n</html>\n";
    let args = json!({"path":"a.html","content":content,"mode":420});
    let call = format!("<|start|>assistant to=write<|message|><atem:function_calls>\n<atem:invoke name=\"write\">\n<atem:parameter name=\"path\">a.html</atem:parameter>\n<atem:parameter name=\"content\">{content}</atem:parameter>\n<atem:parameter name=\"mode\">420</atem:parameter>\n</atem:invoke>\n</atem:function_calls>");
    let input = format!(" to=self<|message|>Two files.<|eom|><|start|>assistant to=commentary<|message|>Writing.<|eom|>{call}<|eom|>{call}");
    let chars = input.chars().collect::<Vec<_>>();
    for size in [1, 2, 7, 31, chars.len()] {
        let chunks = chars.chunks(size).map(|c| c.iter().collect::<String>()).collect::<Vec<_>>();
        let (reasoning, parser, deltas) = glimmer_turn(&chunks.iter().map(String::as_str).collect::<Vec<_>>(), &tools, false).unwrap();
        let mut calls = Vec::<Value>::new();
        let mut pieces = vec![0; 2];
        for mut delta in deltas {
            let index = delta["index"].as_u64().unwrap() as usize;
            pieces[index] += 1;
            if index == calls.len() {
                delta.as_object_mut().unwrap().remove("index");
                calls.push(delta);
            } else {
                assert!(delta.get("id").is_none());
                let combined = calls[index]["function"]["arguments"].as_str().unwrap().to_owned()
                    + delta["function"]["arguments"].as_str().unwrap();
                calls[index]["function"]["arguments"] = json!(combined);
            }
        }
        assert_eq!(calls, parser.calls);
        assert_eq!((reasoning.as_str(), parser.content.as_str()), ("Two files.", "Writing."));
        for call in &calls {
            assert_eq!(serde_json::from_str::<Value>(call["function"]["arguments"].as_str().unwrap()).unwrap(), args);
        }
        if size == 1 {
            assert!(pieces.iter().all(|n| *n > 10), "{pieces:?}");
        }
    }
}

// Glimmer's chat template through minijinja against jinja2's renders (tool/glimmer_template.py, as Hugging Face's
// apply_chat_template renders it): GLIMMER_TEMPLATE_DIR, a folder with its tokenizer.json, generation_config.json,
// chat_template.jinja and the script's cases.json
#[test]
fn glimmer_template_matches_reference() {
    let Some(dir) = std::env::var_os("GLIMMER_TEMPLATE_DIR").map(std::path::PathBuf::from) else {
        eprintln!("GLIMMER_TEMPLATE_DIR not set");
        return;
    };
    let tokens = tokenizer::Tokens::load(&dir.join("x.manifest.txt")).unwrap();
    assert_eq!(tokens.kind, vision::Kind::Glimmer);
    let cases: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("cases.json")).unwrap()).unwrap();
    for case in cases.as_array().unwrap() {
        let prompt = tokens.render(case["messages"].clone(), case["options"].as_object().unwrap().clone()).unwrap();
        let want = case["prompt"].as_str().unwrap();
        let at = prompt.char_indices().zip(want.chars()).find(|((_, a), b)| a != b).map_or(prompt.len().min(want.len()), |((i, _), _)| i);
        assert!(prompt == want, "{}: differs at {at}: {:?} / {:?}", case["name"], &prompt[at..], &want[at.min(want.len())..]);
    }
}

// Glimmer's template (installed packages, or GLIMMER_TEMPLATE_DIR): its tokens, every effort the API takes as its
// strength, an image's one pad (framed by the chat handler), the cache point, its turn read back token by token, also
// one its budget closed
#[test]
fn glimmer_template_round_trip() {
    let mut paths = std::fs::read_dir(crate::paths::default_models())
        .map(|d| d.filter_map(|e| e.ok().map(|e| e.path())).collect::<Vec<_>>())
        .unwrap_or_default();
    paths.retain(|p| p.to_string_lossy().ends_with(".flashbang.zip"));
    let dir = std::env::var_os("GLIMMER_TEMPLATE_DIR").map(|d| std::path::PathBuf::from(d).join("x.manifest.txt"));
    paths.extend(dir.clone());
    for path in paths {
        let tokens = std::sync::Arc::new(tokenizer::Tokens::load(&path).unwrap());
        assert!(tokens.kind == vision::Kind::Glimmer || Some(&path) != dir.as_ref());
        if tokens.kind != vision::Kind::Glimmer {
            continue;
        }
        let id = |t| tokens.tokenizer.token_to_id(t).unwrap();
        assert_eq!(["<|begin_of_text|>", "<|eom|>", "<|eot|>", "<|start|>", "<|message|>", "<|patch|>"].map(id),
                   [200000, 200007, 200008, 200022, 200023, vision::GLIMMER_IMAGE]);
        assert_eq!(vision::Kind::Glimmer.frame(), (&[id("<|image_start|>")][..], &[id("<|image_end|>")][..]));
        assert_eq!(tokens.eos.iter().copied().collect::<Vec<_>>(), [200001, 200008]);
        assert_eq!(tokens.encode(text::GLIMMER_SELF).unwrap(), [328, 19669, id("<|message|>")]);
        let chat = |req: Value| {
            let options = api::chat_options(&req, tokens.kind).unwrap();
            tokens.render(options.messages, options.template).unwrap()
        };
        let user = json!({"role":"user","content":"Weather in Paris?"});
        for effort in [None, Some("none"), Some("minimal"), Some("low"), Some("medium"), Some("high"), Some("xhigh"), Some("max")] {
            for thinking in [None, Some(true), Some(false)] {
                let mut req = json!({"messages":[user]});
                if let Some(e) = effort {
                    req["reasoning_effort"] = json!(e);
                }
                if let Some(t) = thinking {
                    req["enable_thinking"] = json!(t);
                }
                let strength = match effort {
                    None if thinking == Some(false) => 8,
                    None | Some("xhigh" | "max") => 512,
                    Some("high") => 256,
                    Some("medium") => 32,
                    Some(_) => 8,
                };
                let prompt = chat(req);
                assert!(prompt.contains(&format!("\n\nReasoning strength: {strength}.\n\n")), "{prompt}");
                assert!(prompt.starts_with("<|begin_of_text|><|start|>system<|message|>You are an open source"), "{prompt}");
                assert!(prompt.ends_with("<|eot|><|start|>user<|message|>Weather in Paris?<|eot|><|start|>assistant"), "{prompt}");
                assert!(!tokenizer::Tokens::opens_thinking(&prompt));
            }
        }
        // no date unless the client gives one: it would change every prompt's first tokens at midnight
        assert!(!chat(json!({"messages":[user]})).contains("Current date"));
        let dated = chat(json!({"messages":[user],"chat_template_kwargs":{"current_date":"2026-12-18"}}));
        assert!(dated.contains("Current date: 2026-12-18."), "{dated}");
        // an image is one pad (expanded by the chat handler to its grid, between <|image_start|> and <|image_end|>)
        let picture = json!({"role":"user","content":[{"type":"image_url","image_url":{"url":"data:,"}},{"type":"text","text":"What is it?"}]});
        let ids = tokens.encode(&chat(json!({"messages":[picture]}))).unwrap();
        let at = ids.iter().position(|&n| n == vision::GLIMMER_IMAGE).unwrap();
        assert_eq!((ids[at - 1], ids.iter().filter(|&&n| n == vision::GLIMMER_IMAGE).count()), (id("<|message|>"), 1));
        // the cache point: the generation prompt's <|start|>
        let long = json!({"role":"user","content":"Remember this. ".repeat(300)});
        let ids = tokens.encode(&chat(json!({"messages":[long]}))).unwrap();
        assert_eq!(tokens.chat_keeps(&ids), [ids.len() as u32 - 2, ids.len() as u32]);
        // a turn as the template writes it (commentary before the calls, or none), and one its budget closed, read back
        // token by token
        let tools = json!([{"type":"function","function":{"name":"get_weather","parameters":{"properties":{"city":{"type":"string"},"days":{"type":"integer"},"units":{"type":"object"}}}}}]);
        let call = |id: &str, city: &str| json!({"id":id,"type":"function","function":{"name":"get_weather","arguments":{"city":city,"days":2,"units":{"t":"°C"}}}});
        let options = json!({"tools":tools,"add_generation_prompt":false}).as_object().unwrap().clone();
        let prompt = tokens.render(json!([user]), json!({"tools":tools}).as_object().unwrap().clone()).unwrap();
        let close = api::thinking_close(true, tokens.kind);
        let closed = format!("{}Hmm.{close} to=user<|message|>Checking.", text::GLIMMER_SELF);
        for content in ["Checking.", ""] {
            let turn = json!({"role":"assistant","reasoning_content":"Paris.","content":content,"tool_calls":[call("call_1", "Paris"), call("call_2", "Lyon")]});
            let history = tokens.render(json!([user, turn]), options.clone()).unwrap();
            let reply = history.strip_prefix(&prompt).unwrap().strip_suffix("<|eot|>").unwrap().to_owned();
            let commentary = if content.is_empty() { String::new() } else { format!("<|start|>assistant to=commentary<|message|>{content}<|eom|>") };
            assert!(reply.starts_with(&format!(" to=self<|message|>Paris.<|eom|>{commentary}<|start|>assistant to=get_weather<|message|>")), "{reply}");
            let reasoning = &closed[text::GLIMMER_SELF.len()..closed.find("<|eom|>").unwrap()];
            for (text, reasoning) in [(reply.as_str(), "Paris."), (closed.as_str(), reasoning)] {
                let mut detok = text::Detokenizer::new(tokens.clone(), false);
                let mut parser = text::ToolText::new(tools.as_array().unwrap().clone(), tokens.kind);
                for token in tokens.encode(text).unwrap() {
                    let piece = detok.decode(token);
                    let (_, c) = detok.route(&piece, false);
                    parser.push(&c, false).unwrap();
                }
                let piece = detok.flush();
                let (_, c) = detok.route(&piece, true);
                parser.finish(&c, false).unwrap();
                assert_eq!(detok.reasoning, reasoning);
                assert_eq!(parser.content, if text == reply { content } else { "Checking." });
                assert_eq!(parser.calls.len(), if text == reply { 2 } else { 0 });
                for (call, city) in parser.calls.iter().zip(["Paris", "Lyon"]) {
                    let args = serde_json::from_str::<Value>(call["function"]["arguments"].as_str().unwrap()).unwrap();
                    assert_eq!(args, json!({"city":city,"days":2,"units":{"t":"°C"}}));
                }
            }
        }
        assert!(tokens.encode(&close).unwrap().ends_with(&[id("<|eom|>"), id("<|start|>"), id("assistant")]));
    }
}

#[test]
fn streamed_tool_arguments_and_indices() {
    let tools = json!([{"type":"function","function":{"name":"write","parameters":{"properties":{
        "text":{"type":"string"},"count":{"type":["integer","null"]},
        "flag":{"anyOf":[{"type":"boolean"},{"type":"null"}]}
    }}}}]);
    let args = json!({"text":"日本語 🛠️ \"quote\" \\path\n</parameter> literal\n ","count":12,"flag":true});
    let xml = format!(
        "<tool_call>\n<function=write>\n<parameter=text>\n{}\n</parameter>\n<parameter=count>\n12\n</parameter>\n<parameter=flag>\ntrue\n</parameter>\n</function>\n</tool_call>",
        args["text"].as_str().unwrap()
    );
    let json_call = format!("<tool_call>{{\"name\":\"write\",\"arguments\": {args}}}</tool_call>");
    for source in [&xml, &json_call] {
        let input = format!("Before {source}\n{source} After");
        for size in [1, 2, 7, 31, input.len()] {
            let mut parser = text::ToolText::new(tools.as_array().unwrap().clone(), vision::Kind::Qwen);
            let mut calls = Vec::<Value>::new();
            let mut pieces = vec![0; 2];
            let chars = input.chars().collect::<Vec<_>>();
            for chunk in chars.chunks(size) {
                let (_, deltas) = parser
                    .push(&chunk.iter().collect::<String>(), false)
                    .unwrap();
                for mut delta in deltas {
                    let index = delta["index"].as_u64().unwrap() as usize;
                    pieces[index] += 1;
                    if index == calls.len() {
                        assert!(delta["id"].as_str().unwrap().starts_with("call_"));
                        assert_eq!(delta["function"]["name"], "write");
                        delta.as_object_mut().unwrap().remove("index");
                        calls.push(delta);
                    } else {
                        assert!(delta.get("id").is_none());
                        assert!(delta["function"].get("name").is_none());
                        let combined = calls[index]["function"]["arguments"]
                            .as_str()
                            .unwrap()
                            .to_owned()
                            + delta["function"]["arguments"].as_str().unwrap();
                        calls[index]["function"]["arguments"] = json!(combined);
                    }
                }
            }
            parser.finish("", false).unwrap();
            assert_eq!(calls, parser.calls);
            assert_eq!(parser.content, "Before \n After");
            for call in calls {
                assert_eq!(
                    serde_json::from_str::<Value>(call["function"]["arguments"].as_str().unwrap())
                        .unwrap(),
                    args
                );
            }
            if size == 1 {
                assert!(pieces.iter().all(|n| *n > 10), "{pieces:?}");
            }
        }
    }
    for source in [&xml, &json_call] {
        let end = source.find("quote").unwrap();
        let mut parser = text::ToolText::new(tools.as_array().unwrap().clone(), vision::Kind::Qwen);
        let (_, deltas) = parser.push(&source[..end], false).unwrap();
        assert!(!deltas.is_empty());
        assert!(
            deltas[0]["function"]["arguments"]
                .as_str()
                .unwrap()
                .contains("日本語")
        );
        parser.finish("", true).unwrap();
        assert_eq!(parser.calls.len(), 1);
        assert!(
            serde_json::from_str::<Value>(
                parser.calls[0]["function"]["arguments"].as_str().unwrap()
            )
            .is_err()
        );
    }
    let mut parser = text::ToolText::new(tools.as_array().unwrap().clone(), vision::Kind::Qwen);
    assert!(parser.push("<tool_call>{\"name\":\"write\",\"arguments\":{\"text\":\"first\"},\"arguments\":{\"text\":\"second\"}}</tool_call>", true).is_err());
}

#[test]
fn chat_cache_survives_omitted_reasoning() {
    let packages = std::fs::read_dir(crate::paths::default_models())
        .map(|d| {
            d.filter_map(|e| e.ok().map(|e| e.path()))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    for path in packages
        .into_iter()
        .filter(|p| p.to_string_lossy().ends_with(".flashbang.zip"))
    {
        let tokens = tokenizer::Tokens::load(&path).unwrap();
        let user = json!({"role":"user","content":"Remember this. ".repeat(1000)});
        for thinking in [false, true] {
            let options = json!({"enable_thinking":thinking})
                .as_object()
                .unwrap()
                .clone();
            let first = tokens
                .encode(&tokens.render(json!([user]), options.clone()).unwrap())
                .unwrap();
            let next = tokens
                .encode(
                    &tokens
                        .render(
                            json!([user, {"role":"assistant","content":"Yes."},
                {"role":"user","content":"Continue."}]),
                            options,
                        )
                        .unwrap(),
                )
                .unwrap();
            let keep = tokens.chat_keeps(&first);
            if tokens.kind == vision::Kind::Mistral {
                // its cache point is the last user message's [INST], here near the start: none, and the engine keeps
                // the prompt's end, which the next prompt starts with
                assert!(keep.is_empty());
                assert_eq!(first[..], next[..first.len()]);
                continue;
            }
            assert_eq!(keep.len(), 2);
            assert_eq!(keep[1] as usize, first.len());
            let n = keep[0] as usize;
            assert_eq!(first[..n], next[..n]);
            if thinking && !matches!(tokens.kind, vision::Kind::Qwen4 | vision::Kind::Glm | vision::Kind::Glimmer) {
                assert_ne!(first[..], next[..first.len()]); // (Qwen4's, GLM's and Glimmer's turns keep their generation prompt)
            }
        }
    }
}

// /v1/models: each loaded model's name, then its alias unless it is none or the same name; only language models
// have a context
#[test]
fn model_aliases() {
    let (model, image) = ("Qwen-3.8-Flash-Next-Q3", "FLUX-3-Image-Klein-Q4");
    let ids = |model: Option<&str>, image: Option<&str>, aliases: [&str; 2]| {
        let aliases = aliases.map(|a| (!a.is_empty()).then(|| a.to_owned()));
        let list = http::model_list(model, image, aliases, &json!(32768));
        let list = list["data"].as_array().unwrap();
        let contexts = list.iter().filter(|m| m["context_length"] == 32768).count();
        (list.iter().map(|m| m["id"].as_str().unwrap().to_owned()).collect::<Vec<_>>().join(" "), contexts)
    };
    let defaults = crate::paths::ALIASES.map(|(_, default)| default);
    let both = format!("{model} local-model {image} local-diffusion");
    assert_eq!(ids(Some(model), Some(image), defaults), (both, 2));
    assert_eq!(ids(Some(model), None, defaults), (format!("{model} local-model"), 2));
    assert_eq!(ids(None, Some(image), defaults), (format!("{image} local-diffusion"), 0));
    assert_eq!(ids(Some(model), Some(image), ["", ""]), (format!("{model} {image}"), 1));
    assert_eq!(ids(Some(model), Some(image), [model, image]), (format!("{model} {image}"), 1));
}

#[test]
fn shared_memory_cross_language() {
    let exe = root().join(if cfg!(windows) {
        "build/check_ipc.exe"
    } else {
        "build/check_ipc"
    });
    if !exe.is_file() {
        eprintln!("Build tool/check_ipc.cpp first");
        return;
    }
    ipc::check_peer(&exe).unwrap();
}

// DeepSeek's chat template through minijinja against its reference encoder's prompt: a folder with tokenizer.json,
// generation_config.json, chat_template.jinja, conv.json (messages, tools) and expected.txt (encoding/encoding.py's)
#[test]
fn dsf_template_matches_reference() {
    let Some(dir) = std::env::var_os("DSF_TEMPLATE_DIR").map(std::path::PathBuf::from) else {
        eprintln!("DSF_TEMPLATE_DIR not set");
        return;
    };
    let tokens = tokenizer::Tokens::load(&dir.join("x.manifest.txt")).unwrap();
    assert_eq!(tokens.kind, vision::Kind::DeepSeek);
    let conv: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("conv.json")).unwrap()).unwrap();
    let mut options = serde_json::Map::new();
    options.insert("tools".into(), conv["tools"].clone());
    let prompt = tokens.render(conv["messages"].clone(), options).unwrap();
    assert_eq!(prompt, std::fs::read_to_string(dir.join("expected.txt")).unwrap());
    assert!(tokenizer::Tokens::opens_thinking(&prompt));
}

fn hy_tools() -> Value {
    json!([{"type":"function","function":{"name":"read_file","parameters":{"properties":{"path":{"type":"string"},"lines":{"type":"integer"},"opts":{"type":"object"}}}}},
           {"type":"function","function":{"name":"bash","parameters":{"properties":{"command":{"type":"string"}}}}},
           {"type":"function","function":{"name":"list","parameters":{"properties":{}}}}])
}

#[test]
fn hy_tool_calls_across_every_boundary() {
    let tools = hy_tools();
    let tools = tools.as_array().unwrap();
    let args = |call: &Value| serde_json::from_str::<Value>(call["function"]["arguments"].as_str().unwrap()).unwrap();
    let new = || text::ToolText::new(tools.clone(), vision::Kind::Hy);
    // as the template writes them, and with newlines between the tags; a value may hold GLM's tags, or its own end tag
    let texts = [
        "Let me look.<tool_calls:opensource><tool_call:opensource>read_file<arg_key:opensource>path</arg_key:opensource><arg_value:opensource>src/a b.py</arg_value:opensource><arg_key:opensource>lines</arg_key:opensource><arg_value:opensource>12</arg_value:opensource><arg_key:opensource>opts</arg_key:opensource><arg_value:opensource>{\"deep\": [1, true]}</arg_value:opensource></tool_call:opensource><tool_call:opensource>bash<arg_key:opensource>command</arg_key:opensource><arg_value:opensource>echo \"</arg_value></arg_value:opensource> <tool_call>\" </arg_value:opensource></tool_call:opensource><tool_call:opensource>list</tool_call:opensource></tool_calls:opensource>",
        "Let me look.<tool_calls:opensource>\n<tool_call:opensource>read_file\n<arg_key:opensource>path</arg_key:opensource>\n<arg_value:opensource>src/a b.py</arg_value:opensource>\n<arg_key:opensource>lines</arg_key:opensource>\n<arg_value:opensource>12</arg_value:opensource>\n<arg_key:opensource>opts</arg_key:opensource>\n<arg_value:opensource>{\"deep\": [1, true]}</arg_value:opensource>\n</tool_call:opensource>\n<tool_call:opensource>bash\n<arg_key:opensource>command</arg_key:opensource>\n<arg_value:opensource>echo \"</arg_value></arg_value:opensource> <tool_call>\" </arg_value:opensource>\n</tool_call:opensource>\n<tool_call:opensource>list\n</tool_call:opensource>\n</tool_calls:opensource>",
    ];
    for text in texts {
        for split in text.char_indices().map(|(i, _)| i) {
            let mut parser = new();
            let (a, _) = parser.push(&text[..split], false).unwrap();
            let (b, _) = parser.push(&text[split..], true).unwrap();
            assert_eq!(a + &b, "Let me look.", "{split}");
            assert_eq!(parser.calls.len(), 3);
            assert_eq!(args(&parser.calls[0]), json!({"path":"src/a b.py","lines":12,"opts":{"deep":[1,true]}}));
            assert_eq!(args(&parser.calls[1]), json!({"command":"echo \"</arg_value></arg_value:opensource> <tool_call>\" "}));
            assert_eq!(parser.calls[2]["function"], json!({"name":"list","arguments":"{}"}));
        }
        // a character at a time: the deltas add up to the calls
        let mut parser = new();
        let (mut content, mut streamed) = (String::new(), vec![String::new(); 3]);
        for c in text.chars() {
            let (text, deltas) = parser.push(&c.to_string(), false).unwrap();
            content += &text;
            for d in deltas {
                streamed[d["index"].as_u64().unwrap() as usize] += d["function"]["arguments"].as_str().unwrap();
            }
        }
        parser.finish("", false).unwrap();
        assert_eq!(content, "Let me look.");
        for (call, streamed) in parser.calls.iter().zip(streamed) {
            assert_eq!(call["function"]["arguments"], json!(streamed));
        }
    }
    // without tools the tags are text; an unknown tool, a call that never ends and a value that is not its type's JSON fail
    let mut parser = text::ToolText::new(Vec::new(), vision::Kind::Hy);
    assert_eq!(parser.push(texts[0], true).unwrap().0, texts[0]);
    assert_eq!(new().push("<tool_calls:opensource><tool_call:opensource>shot</tool_call:opensource>", false).unwrap_err().message, "Model emitted an unknown tool: shot");
    assert!(new().push("<tool_calls:opensource><tool_call:opensource>bash<arg_key:opensource>command</arg_key:opensource>", true).is_err());
    assert!(new().push("<tool_call:opensource>read_file<arg_key:opensource>lines</arg_key:opensource><arg_value:opensource>twelve</arg_value:opensource></tool_call:opensource>", true).is_err());
    // cut by the output limit inside a call: its arguments so far
    let mut parser = new();
    parser.finish("<tool_calls:opensource><tool_call:opensource>bash<arg_key:opensource>command</arg_key:opensource><arg_value:opensource>echo hi</arg_va", true).unwrap();
    assert_eq!(parser.calls[0]["function"]["arguments"], r#"{"command":"echo hi"#);
}

// Hy4.1's chat template through minijinja against jinja2's renders (tool/hy_template.py), then its tokens, efforts, cache
// point, image pad, and its turn read back through the parser, also one its budget closed: HY_TEMPLATE_DIR, a folder with
// its tokenizer.json, generation_config.json, chat_template.jinja and the script's cases.json
#[test]
fn hy_template_matches_reference() {
    let Some(dir) = std::env::var_os("HY_TEMPLATE_DIR").map(std::path::PathBuf::from) else {
        eprintln!("HY_TEMPLATE_DIR not set");
        return;
    };
    let tokens = std::sync::Arc::new(tokenizer::Tokens::load(&dir.join("x.manifest.txt")).unwrap());
    assert_eq!(tokens.kind, vision::Kind::Hy);
    let cases: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("cases.json")).unwrap()).unwrap();
    for case in cases.as_array().unwrap() {
        let prompt = tokens.render(case["messages"].clone(), case["options"].as_object().unwrap().clone());
        let Some(want) = case["prompt"].as_str() else {
            assert!(prompt.is_err(), "{}: renders", case["name"]);
            continue;
        };
        let prompt = prompt.unwrap();
        let at = prompt.char_indices().zip(want.chars()).find(|((_, a), b)| a != b).map_or(prompt.len().min(want.len()), |((i, _), _)| i);
        assert!(prompt == want, "{}: differs at {at}: {:?} / {:?}", case["name"], &prompt[at..], &want[at.min(want.len())..]);
    }

    let id = |t| tokens.tokenizer.token_to_id(t).unwrap();
    assert_eq!(tokens.eos.iter().copied().collect::<Vec<_>>(), [120025]);
    assert_eq!(id("<｜hy_image▁pad:opensource｜>"), vision::HY_IMAGE);
    let user = json!({"role":"user","content":"Weather in Paris?"});
    let chat = |req: Value| {
        let options = api::chat_options(&req, tokens.kind).unwrap();
        tokens.render(options.messages, options.template).unwrap()
    };
    for effort in [Value::Null, json!("none"), json!("minimal"), json!("low"), json!("medium"), json!("high"), json!("xhigh"), json!("max")] {
        for thinking in [None, Some(true), Some(false)] {
            let mut req = json!({"messages":[user],"reasoning_effort":effort});
            if let Some(t) = thinking {
                req["enable_thinking"] = json!(t);
            }
            let off = match effort.as_str() {
                None => thinking == Some(false),
                Some(e) => e == "none" || e == "minimal",
            };
            let prompt = chat(req);
            assert!(prompt.contains(if off { "reasoning_effort:no_think" } else { "reasoning_effort:high" }), "{prompt}");
            assert!(prompt.ends_with(if off { "<think:opensource></think:opensource>" } else { "<think:opensource>" }), "{prompt}");
            assert_eq!(tokenizer::Tokens::opens_thinking(&prompt), !off);
        }
    }
    // a call without arguments, however a client writes that
    for args in [json!({}), json!("{}"), json!(""), Value::Null] {
        let turn = json!({"role":"assistant","content":"","tool_calls":[{"id":"a","type":"function","function":{"name":"list","arguments":args}}]});
        let prompt = chat(json!({"messages":[user, turn, {"role":"tool","tool_call_id":"a","content":"x"}],"tools":hy_tools()}));
        assert!(prompt.contains("<tool_call:opensource>list</tool_call:opensource></tool_calls:opensource>"), "{prompt}");
    }
    // the cache point: the generation prompt's start token
    let long = json!({"role":"user","content":"Remember this. ".repeat(300)});
    let ids = tokens.encode(&chat(json!({"messages":[long]}))).unwrap();
    let keep = tokens.chat_keeps(&ids);
    assert_eq!(ids[keep[0] as usize..], tokens.encode("<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>").unwrap());
    // an image is one pad, between its start and end tokens
    let picture = json!({"role":"user","content":[{"type":"image_url","image_url":{"url":"data:,"}},{"type":"text","text":"What is it?"}]});
    let ids = tokens.encode(&chat(json!({"messages":[picture]}))).unwrap();
    let at = ids.iter().position(|&n| n == vision::HY_IMAGE).unwrap();
    assert_eq!((ids[at - 1], ids[at + 1]), (120118, 120119));
    assert_eq!(ids.iter().filter(|&&n| n == vision::HY_IMAGE).count(), 1);
    // a turn as the template writes it, and one its budget closed, token by token
    let tools = hy_tools();
    let options = json!({"tools":tools,"add_generation_prompt":false}).as_object().unwrap().clone();
    let prompt = tokens.render(json!([user]), json!({"tools":tools}).as_object().unwrap().clone()).unwrap();
    let close = api::thinking_close(true, tokens.kind);
    assert_eq!(tokens.encode(&close).unwrap().last(), Some(&id("</think:opensource>")));
    let calls = [json!({"path":"é.py","lines":3,"opts":{"t":"°C"}}), json!({"command":"echo 🛠️\n"})];
    for content in ["Checking.", ""] {
        let turn = json!({"role":"assistant","reasoning_content":"Paris.","content":content,"tool_calls":[
            {"id":"a","type":"function","function":{"name":"read_file","arguments":calls[0]}},
            {"id":"b","type":"function","function":{"name":"bash","arguments":calls[1]}}]});
        let history = tokens.render(json!([user, turn]), options.clone()).unwrap();
        let reply = history.strip_prefix(&prompt).unwrap().strip_suffix("<｜hy_end:opensource｜>").unwrap();
        for (text, want) in [(reply.to_owned(), content), (format!("Hmm.{close}Checking."), "Checking.")] {
            let mut detok = text::Detokenizer::new(tokens.clone(), true);
            let mut parser = text::ToolText::new(tools.as_array().unwrap().clone(), tokens.kind);
            for token in tokens.encode(&text).unwrap() {
                let piece = detok.decode(token);
                let (_, c) = detok.route(&piece, false);
                parser.push(&c, false).unwrap();
            }
            let tail = detok.flush();
            let (_, c) = detok.route(&tail, true);
            parser.finish(&c, false).unwrap();
            assert_eq!(detok.reasoning, text[..text.find("</think:opensource>").unwrap()]);
            assert_eq!(parser.content, want);
            assert_eq!(parser.calls.len(), if text == reply { 2 } else { 0 });
            for (call, want) in parser.calls.iter().zip(&calls) {
                assert_eq!(&serde_json::from_str::<Value>(call["function"]["arguments"].as_str().unwrap()).unwrap(), want);
            }
        }
    }
}
