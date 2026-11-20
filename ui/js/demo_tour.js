// ==============================================================================
// PURANANURU RAG — AUTOMATED DEMO TOUR (MATCHING TRANSCRIPT SECONDS EXACTLY)
// ==============================================================================
// Timeline matched to demo-recording-guide.md transcript:
// Scene 1: Opening Hook (0:00 - 0:12) [12s]
// Scene 2: Homepage & Welcome Cards Tour (0:12 - 0:30) [18s]
// Scene 3: English Conceptual Query (0:30 - 1:00) [30s]
// Scene 4: Classical Tamil Query (1:00 - 1:30) [30s]
// Scene 5: Conversational Thanglish Query (1:30 - 2:00) [30s]
// Scene 6: Direct Verse Lookup & Poet Attribution (2:00 - 2:20) [20s]
// Scene 7: Literary Collections Tour (2:20 - 2:45) [25s]
// Scene 8: Golden Dataset Benchmark Evaluation (2:45 - 3:20) [35s]
// Scene 9: Closing & Call to Action (3:20 - 3:35) [15s]
// Total Duration: ~3m 35s
// ==============================================================================

export function setupDemoTour({ ask, newChat, setView, isBusy, getLog, getComposerInput, grow }) {
  let isRunning = false;
  let abortTour = false;

  const demoBtn = document.getElementById("demoBtn");

  function setDemoBtnState(running, label = "Stop Demo") {
    if (!demoBtn) return;
    if (running) {
      demoBtn.classList.add("running");
      demoBtn.innerHTML = `<span class="demo-pulse"></span> ${label}`;
      demoBtn.setAttribute("title", "Stop automated demo tour");
      demoBtn.setAttribute("aria-label", "Stop Demo Tour");
    } else {
      demoBtn.classList.remove("running");
      demoBtn.innerHTML = `🎬 Auto Demo`;
      demoBtn.setAttribute("title", "Start Automated Demo Tour for Video Recording");
      demoBtn.setAttribute("aria-label", "Auto Demo Tour");
    }
  }

  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

  function setSceneInfo(title, cue) {
    console.log(`[Demo Tour] ${title} | Cue: ${cue || ""}`);
  }

  async function waitWithCountdown(seconds, sceneTitle, cue) {
    setSceneInfo(sceneTitle, cue);
    for (let rem = seconds; rem > 0; rem--) {
      if (abortTour) return false;
      await sleep(1000);
    }
    return !abortTour;
  }

  async function typeQuery(text, charDelay = 45) {
    const input = getComposerInput();
    input.value = "";
    input.focus();
    grow();

    for (let i = 0; i < text.length; i++) {
      if (abortTour) return false;
      input.value += text[i];
      grow();
      await sleep(charDelay + (Math.random() * 20 - 10));
    }
    await sleep(400);
    return true;
  }

  async function waitForResponse(timeoutSec = 40) {
    let start = Date.now();
    // Wait for busy to become true
    while (!isBusy() && (Date.now() - start) < 3000) {
      if (abortTour) return false;
      await sleep(100);
    }
    // Wait for streaming to finish
    start = Date.now();
    while (isBusy() && (Date.now() - start) < timeoutSec * 1000) {
      if (abortTour) return false;
      await sleep(250);
    }
    await sleep(600);
    return true;
  }

  async function smoothScrollDown(targetTop, duration = 1800) {
    const log = getLog();
    if (!log) return;
    const startTop = log.scrollTop;
    const diff = (targetTop ?? log.scrollHeight) - startTop;
    const startTime = performance.now();

    return new Promise((resolve) => {
      function step(now) {
        if (abortTour) return resolve();
        const elapsed = now - startTime;
        const progress = Math.min(elapsed / duration, 1);
        const ease = 0.5 - Math.cos(progress * Math.PI) / 2;
        log.scrollTop = startTop + diff * ease;
        if (progress < 1) requestAnimationFrame(step);
        else resolve();
      }
      requestAnimationFrame(step);
    });
  }

  async function startDemo() {
    if (isRunning) return;
    isRunning = true;
    abortTour = false;
    setDemoBtnState(true, "Starts in 3s · Stop");

    try {
      // 3-second recording start countdown shown on button
      for (let c = 3; c > 0; c--) {
        if (abortTour) return;
        setDemoBtnState(true, `Starts in ${c}s · Stop`);
        setSceneInfo(
          `Recording starts in ${c}s...`,
          "Press Win + Alt + R now to start recording your screen."
        );
        await sleep(1000);
      }
      if (abortTour) return;
      setDemoBtnState(true, "Stop Demo");

      // =======================================================================
      // SCENE 1: Opening Hook (0:00 - 0:12) [12s]
      // =======================================================================
      newChat();
      await waitWithCountdown(
        12,
        "Scene 1/8: Opening Hook · Purananuru RAG",
        '"This is Purananuru — a 2,000-year-old Tamil anthology of 400 poems on war, love, kings, and philosophy. I built an AI system to bring these ancient voices to life."'
      );
      if (abortTour) return;

      // =======================================================================
      // SCENE 2: Welcome Cards Tour (0:12 - 0:30) [18s]
      // =======================================================================
      setSceneInfo(
        "Scene 2/8: Homepage & Theme Cards Tour",
        '"The interface greets you in Tamil — வணக்கம். From here you can explore poem meanings, historical context, and literary themes in Tamil, English, or Thanglish."'
      );

      const cards = document.querySelectorAll("#cards .tile");
      for (let i = 0; i < cards.length && i < 4; i++) {
        if (abortTour) return;
        cards[i].style.transition = "transform 0.4s ease, outline 0.4s ease";
        cards[i].style.outline = "2px solid rgba(226, 135, 67, 0.9)";
        cards[i].style.transform = "translateY(-4px)";
        await waitWithCountdown(4, "Scene 2/8: Exploring Theme Cards", '"Explore poem meanings, historical context, ancient kings, and multilingual queries."');
        cards[i].style.outline = "none";
        cards[i].style.transform = "none";
      }
      await waitWithCountdown(2, "Scene 2/8: Ready for Search", '"All available from a single, intuitive search interface."');
      if (abortTour) return;

      // =======================================================================
      // SCENE 3: English Conceptual Query (0:30 - 1:00) [30s total]
      // =======================================================================
      setSceneInfo(
        "Scene 3/8: English Conceptual Query",
        '"I\'ll ask in English first. The hybrid retrieval engine combines LaBSE vector embeddings with PostgreSQL full-text search."'
      );
      newChat();
      await sleep(1000);

      const q1 = "What does Purananuru say about universal brotherhood?";
      const typed1 = await typeQuery(q1, 40);
      if (!typed1 || abortTour) return;

      getComposerInput().value = "";
      grow();
      ask(q1);

      setSceneInfo(
        "Scene 3/8: Generating Response in English...",
        '"The hybrid search ranks candidates across 400 verses to find the most relevant classical poems."'
      );
      await waitForResponse(35);
      if (abortTour) return;

      await smoothScrollDown(null, 1800);

      // 14 seconds pause for narration
      await waitWithCountdown(
        14,
        "Scene 3/8: Grounded Answer & Verse Citations",
        '"The AI responds in English, grounding its answer in real verses. Notice the verse cards below with poet names, translations, and tinai classifications."'
      );
      if (abortTour) return;

      // =======================================================================
      // SCENE 4: Classical Tamil Query (1:00 - 1:30) [30s total]
      // =======================================================================
      setSceneInfo(
        "Scene 4/8: Classical Tamil Query · யாதும் ஊரே யாவரும் கேளிர்",
        '"Now in Tamil. The query processor detects Tamil script automatically and runs the retrieval pipeline in Tamil mode."'
      );
      newChat();
      await sleep(1200);

      const q2 = "யாதும் ஊரே யாவரும் கேளிர்";
      const typed2 = await typeQuery(q2, 60);
      if (!typed2 || abortTour) return;

      getComposerInput().value = "";
      grow();
      ask(q2);

      setSceneInfo(
        "Scene 4/8: Generating Response in Classical Tamil...",
        '"Generating fluent Tamil explanation based on Kaniyan Poongundranar\'s Verse 192."'
      );
      await waitForResponse(35);
      if (abortTour) return;

      await smoothScrollDown(null, 1800);

      // 14 seconds pause for narration
      await waitWithCountdown(
        14,
        "Scene 4/8: Tamil Grounding & Verse Cards",
        '"The AI responds entirely in Tamil — same grounding, same citations. This is language-adaptive AI — it mirrors the language you use."'
      );
      if (abortTour) return;

      // =======================================================================
      // SCENE 5: Conversational Thanglish Query (1:30 - 2:00) [30s total]
      // =======================================================================
      setSceneInfo(
        "Scene 5/8: Conversational Thanglish Query",
        '"Thanglish — the natural mix of Tamil and English that millions use every day. The system detects it and transliterates it to Tamil internally."'
      );
      newChat();
      await sleep(1200);

      const q3 = "yaadhum oorey pathi enna solranga bro?";
      const typed3 = await typeQuery(q3, 40);
      if (!typed3 || abortTour) return;

      getComposerInput().value = "";
      grow();
      ask(q3);

      setSceneInfo(
        "Scene 5/8: AI Responding in Conversational Style...",
        '"Matching the informal conversational tone while maintaining grounding in Verse 192."'
      );
      await waitForResponse(35);
      if (abortTour) return;

      await smoothScrollDown(null, 1800);

      // 14 seconds pause for narration
      await waitWithCountdown(
        14,
        "Scene 5/8: Cultural Fluency in Thanglish",
        '"See how the AI matches the casual, conversational tone of the question — natural, not stiff. It\'s cultural fluency built into the retrieval pipeline."'
      );
      if (abortTour) return;

      // =======================================================================
      // SCENE 6: Direct Verse Lookup & Poet Attribution (2:00 - 2:20) [20s]
      // =======================================================================
      setSceneInfo(
        "Scene 6/8: Exact Verse Lookup · Showing Poet Attribution",
        '"You can also ask for a specific verse by number — using plain English ordinals. Watch."'
      );
      newChat();
      await sleep(1200);

      const q4 = "retrieve the second poem";
      const typed4 = await typeQuery(q4, 45);
      if (!typed4 || abortTour) return;

      getComposerInput().value = "";
      grow();
      ask(q4);

      setSceneInfo(
        "Scene 6/8: Retrieved Verse 2 · Poet: முரஞ்சியூர் முடிநாகராயர்",
        '"Verse 2, by முரஞ்சியூர் முடிநாகராயர் — praising Cheraman Perunchotru Uthiyan Cheralathan. Exact retrieval with poet attribution in under a second."'
      );
      await waitForResponse(20);
      if (abortTour) return;

      await smoothScrollDown(null, 1200);

      // 12 seconds pause for narration
      await waitWithCountdown(
        12,
        "Scene 6/8: Poet & Tinai Attribution",
        '"Verse 2 by முரஞ்சியூர் முடிநாகராயர் — exact retrieval with poet attribution, classical tinai, and thurai classification."'
      );
      if (abortTour) return;

      // =======================================================================
      // SCENE 7: Literary Collections Tour (2:20 - 2:45) [25s total]
      // =======================================================================
      setSceneInfo(
        "Scene 7/8: Literary Collections · Themes, Poets, & Thinai",
        '"The Literary Collections section lets you browse by theme, by poet, or by tinai — the classical Sangam genre system."'
      );
      setView("collections");

      // Pause 7s while browsing themes
      await waitWithCountdown(
        7,
        "Scene 7/8: Browsing Themes & Poets",
        '"Browse War & Valor, Generosity, Kings & Cities, or famous poets like Avvaiyar, Kapilar, and Kaniyan Poongundranar."'
      );

      // Click "War & Valor"
      const warCard = document.querySelector("#panel .tile");
      if (warCard) {
        setSceneInfo(
          "Scene 7/8: Exploring 'War & Valor' Theme...",
          '"Each collection tile triggers an automatic retrieval query against the 400-poem corpus."'
        );
        warCard.style.outline = "2px solid #e28743";
        await sleep(1000);
        warCard.click();
        await waitForResponse(30);

        // 13 seconds pause for narration
        await waitWithCountdown(
          13,
          "Scene 7/8: War & Valor Collection Results",
          '"Each collection executes a real hybrid search query against the 400-verse database, surfacing thematic Sangam verses."'
        );
      }
      if (abortTour) return;

      // =======================================================================
      // SCENE 8: Golden Dataset & Benchmark Evaluation (2:45 - 3:20) [35s total]
      // =======================================================================
      setSceneInfo(
        "Scene 8/8: Golden Dataset Benchmark · Testing Evaluation Query Q01",
        '"To ensure grounded accuracy, the system is backed by a Golden Dataset of all 400 verses, evaluated against an 80-question benchmark suite."'
      );
      newChat();
      await sleep(1200);

      const q8 = "According to Kudapulaviyanar in Verse 18, what is the relationship between food, water, land, and life?";
      const typed8 = await typeQuery(q8, 35);
      if (!typed8 || abortTour) return;

      getComposerInput().value = "";
      grow();
      ask(q8);

      setSceneInfo(
        "Scene 8/8: Evaluating retrieval against ground-truth Verse 18...",
        '"Testing complex conceptual retrieval across 7 evaluation categories (Recall@1, Recall@5, Recall@50)."'
      );
      await waitForResponse(35);
      if (abortTour) return;

      await smoothScrollDown(null, 1500);

      // 16 seconds pause for narration
      await waitWithCountdown(
        16,
        "Scene 8/8: Ground-Truth Citation (Verse 18)",
        '"Notice the exact citation to Verse 18: \'நீரும் நிலமும் புணரியோர்\'. Ground-truth verification across 80 benchmark questions ensures zero hallucination."'
      );
      if (abortTour) return;

      // =======================================================================
      // SCENE 9: Closing & Call to Action (3:20 - 3:35) [15s]
      // =======================================================================
      await waitWithCountdown(
        15,
        "🎉 Demo Complete! · Purananuru RAG",
        '"Built with Python, FastAPI, PostgreSQL pgvector, LaBSE, and Sarvam AI. யாதும் ஊரே யாவரும் கேளிர். Star on GitHub! (Press Win + Alt + R to stop recording)."'
      );

    } catch (e) {
      console.error("Demo tour error:", e);
      setSceneInfo("Tour finished.", "Demo completed.");
    } finally {
      stopDemo();
    }
  }

  function stopDemo(customMsg) {
    isRunning = false;
    if (customMsg) setSceneInfo(customMsg, "");
    setDemoBtnState(false);
  }

  // Hook button (single button that switches between Auto Demo and Stop Demo)
  if (demoBtn) {
    demoBtn.onclick = (e) => {
      e.preventDefault();
      if (!isRunning) {
        console.log("🎬 User started demo tour.");
        startDemo();
      } else {
        console.log("🎬 User stopped demo tour.");
        abortTour = true;
        stopDemo("Demo stopped by user.");
      }
    };
  }

  // Auto-start if URL has ?demo=1 or ?demo=true
  const urlParams = new URLSearchParams(window.location.search);
  if (urlParams.get("demo") === "1" || urlParams.get("demo") === "true") {
    setTimeout(startDemo, 1200);
  }

  // Expose global for console triggering
  window.startAutoDemo = startDemo;
  window.stopAutoDemo = stopDemo;
  console.log("✅ Auto Demo Tour module ready with transcript-timed navigation.");
}
