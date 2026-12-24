use crate::{
    api::{ApiError, Result, Sampling},
    backend::{Backend, Session, Submit, Token},
    ipc,
};
use serde_json::{Value, json};
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::task::JoinSet;

#[derive(Default)]
pub struct Test {
    pub state: Mutex<Value>,
    running: AtomicBool,
    cancel: AtomicBool,
}

impl Test {
    pub fn stop(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    pub fn start(self: &Arc<Self>, backend: Arc<Backend>) -> Result<Value> {
        let (session, meta) = backend.ready()?;
        {
            let state = backend.lock();
            if !state.seqs.is_empty() || !state.waiting.is_empty() {
                return Err(ApiError::bad(
                    "Finish active requests before starting the speed test",
                    "",
                ));
            }
        }
        if self.running.swap(true, Ordering::AcqRel) {
            return Err(ApiError::bad("A speed test is already running", ""));
        }
        self.cancel.store(false, Ordering::Relaxed);
        let streams = meta["slots"].as_u64().unwrap_or(1).clamp(1, 64) as usize;
        let settings = backend
            .lock()
            .frames
            .get(&ipc::CONFIG)
            .map(|r| r.body.clone())
            .unwrap_or_default();
        let initial = json!({"status":"running","phase":"Preparing","model":session.model,"load_streams":streams,
            "started":crate::unix_nanos() as f64 / 1e9,"settings":serde_json::from_slice::<Value>(&settings).ok()});
        *self.state.lock().unwrap() = initial.clone();
        let test = self.clone();
        tokio::spawn(async move {
            let result = tokio::time::timeout(Duration::from_secs(90), async {
                for (name, count) in [("single", 1), ("loaded", streams)] {
                    test.state.lock().unwrap()["phase"] = json!(format!(
                        "Warming {count} stream{}",
                        if count == 1 { "" } else { "s" }
                    ));
                    let result = test
                        .phase(&backend, &session, &meta, &settings, count)
                        .await?;
                    test.state.lock().unwrap()[name] = result;
                }
                Ok::<_, ApiError>(())
            })
            .await;
            let mut state = test.state.lock().unwrap();
            match result {
                Ok(Ok(())) => {
                    state["status"] = json!("done");
                    state["phase"] = json!("Complete");
                }
                Ok(Err(error)) => {
                    state["status"] = json!(if test.cancel.load(Ordering::Relaxed) {
                        "cancelled"
                    } else {
                        "error"
                    });
                    state["phase"] = json!(error.message);
                }
                Err(_) => {
                    state["status"] = json!("error");
                    state["phase"] = json!("Timed out after 90 seconds; no comparable result");
                }
            }
            test.running.store(false, Ordering::Release);
        });
        Ok(initial)
    }

    async fn phase(
        &self,
        backend: &Arc<Backend>,
        session: &Arc<Session>,
        meta: &Value,
        settings: &[u8],
        streams: usize,
    ) -> Result<Value> {
        let topics = [
            "a lighthouse keeper",
            "a clockmaker",
            "a wandering musician",
            "a baker",
            "a librarian",
            "a sailor",
            "a gardener",
            "a cartographer",
        ];
        let counts = Arc::new(
            (0..streams)
                .map(|_| AtomicUsize::new(0))
                .collect::<Vec<_>>(),
        );
        let mut jobs = JoinSet::new();
        let mut ids = Vec::new();
        // Inkling's, GLM's and Glimmer's templates have no thinking switch: their least effort; Hy's is no_think
        let least = match session.tokens.kind {
            crate::vision::Kind::Inkling => Some("none"),
            crate::vision::Kind::Glm | crate::vision::Kind::Glimmer => Some("low"),
            crate::vision::Kind::Hy => Some("no_think"),
            _ => None,
        };
        for index in 0..streams {
            let prompt = session.tokens.render(json!([
                {"role":"system","content":"Write a long, detailed story in plain paragraphs. Keep introducing new events and characters."},
                {"role":"user","content":format!("Tell a story about {} in village number {}. Begin at dawn and describe the whole day.",topics[index%topics.len()],index)}
            ]), [("enable_thinking".into(),json!(false))].into_iter().chain(least.map(|e| ("reasoning_effort".into(), json!(e)))).collect())
                .map_err(|e| ApiError::bad(e.to_string(), ""))?;
            let prompt = session
                .tokens
                .encode(&prompt)
                .map_err(|e| ApiError::bad(e.to_string(), ""))?;
            let maximum = (meta["ctx"].as_u64().unwrap_or(0) as usize)
                .saturating_sub(prompt.len())
                .min(16000);
            if maximum < 512 {
                return Err(ApiError::bad(
                    "The speed test needs at least 512 tokens of context after its prompt",
                    "",
                ));
            }
            let sampling =
                Sampling::parse(&json!({"temperature":0,"seed":42}), session.tokens.vocab, &Value::Null)?;
            let mut generation = backend.submit(
                session,
                Submit {
                    ids: &prompt,
                    maximum,
                    sampling: &sampling,
                    stops: &[],
                    pictures: &[],
                    keep: &[],
                    think: None,
                },
            )?;
            ids.push(generation.id);
            let counts = counts.clone();
            jobs.spawn(async move {
                loop {
                    match generation.next().await? {
                        Token::Id(_) => {
                            counts[index].fetch_add(1, Ordering::Relaxed);
                        }
                        _ => {
                            return Err::<(), _>(ApiError::unavailable(
                                "A test stream ended before the measurement finished",
                            ));
                        }
                    }
                }
            });
        }
        let mut ready = None;
        let mut baseline = None;
        let mut halfway = None;
        let mut clock = tokio::time::interval(Duration::from_millis(100));
        let outcome = loop {
            tokio::select! {
                done = jobs.join_next() => {
                    break done.unwrap().map_err(|e| ApiError::unavailable(e.to_string()))?.and_then(|_| Err(ApiError::unavailable("Test stream stopped")));
                }
                _ = clock.tick() => {}
            }
            if self.cancel.load(Ordering::Relaxed) {
                break Err(ApiError::bad("Cancelled", ""));
            }
            {
                let state = backend.lock();
                if state
                    .session
                    .as_ref()
                    .is_none_or(|s| !Arc::ptr_eq(s, session))
                {
                    break Err(ApiError::unavailable("Model changed during the speed test"));
                }
                if state
                    .frames
                    .get(&ipc::CONFIG)
                    .is_none_or(|r| r.body != settings)
                {
                    break Err(ApiError::bad(
                        "Settings changed; run the speed test again",
                        "",
                    ));
                }
                if state
                    .seqs
                    .keys()
                    .chain(state.waiting.keys())
                    .any(|id| !ids.contains(id))
                {
                    break Err(ApiError::bad(
                        "Another request arrived; run the speed test when idle",
                        "",
                    ));
                }
            }
            let values = counts
                .iter()
                .map(|n| n.load(Ordering::Relaxed))
                .collect::<Vec<_>>();
            if values.iter().any(|&n| n == 0) {
                continue;
            }
            let warm = ready.get_or_insert_with(Instant::now);
            if warm.elapsed() < Duration::from_secs(2) {
                continue;
            }
            let total: usize = values.iter().sum();
            let (start, n0) = *baseline.get_or_insert((Instant::now(), total));
            let seconds = start.elapsed().as_secs_f64();
            self.state.lock().unwrap()["phase"] = json!(format!(
                "Measuring {streams} stream{} · {:.0}s left",
                if streams == 1 { "" } else { "s" },
                (8. - seconds).max(0.).ceil()
            ));
            if seconds >= 4. && halfway.is_none() {
                halfway = Some((seconds, total - n0));
            }
            if seconds >= 8. {
                let (half_seconds, half_tokens) = halfway.unwrap();
                break Ok(
                    json!({"streams":streams,"tokens":total-n0,"seconds":seconds,"tok_s":(total-n0) as f64 / seconds,
                    "first_half_tok_s":half_tokens as f64 / half_seconds,"second_half_tok_s":(total-n0-half_tokens) as f64/(seconds-half_seconds).max(0.001)}),
                );
            }
        };
        jobs.abort_all();
        while jobs.join_next().await.is_some() {}
        for _ in 0..200 {
            if !backend.lock().seqs.keys().any(|id| ids.contains(id)) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        outcome
    }
}
