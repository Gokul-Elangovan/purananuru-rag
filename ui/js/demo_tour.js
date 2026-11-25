// ==============================================================================
// PURANANURU RAG — AUTOMATED DEMO TOUR (MATCHING TRANSCRIPT SECONDS EXACTLY)
// ==============================================================================
// Timeline matched to demo-recording-guide.md transcript:
// Scene 1: Opening Hook (0:00 - 0:12) [12s]
// Scene 2: Homepage & Welcome Cards Tour (0:12 - 0:28) [16s]
// Scene 3: Query 1 · ஔவையார் அதியமான் பத்தி என்ன பாட்டு பாடினாங்க? (0:28 - 0:54) [26s]
// Scene 4: Query 2 · வரி வசூல் - யானை புகுந்த நிலம் போன்ற உவமை (0:54 - 1:26) [32s]
// Scene 5: Query 3 · 'Porulathikaram' chapter in Tolkappiyam (1:26 - 1:54) [28s]
// Scene 6: Query 4 · தீதும் நன்றும் பிறர்தர வாரா தத்துவக் கருத்து (1:54 - 2:22) [28s]
// Scene 7: Query 5 · Kaniyan Poongundranar 'Yaadhum oore' எத்தனாவது பாட்டு? (2:22 - 2:50) [28s]
// Scene 8: Literary Collections Tour (2:50 - 3:12) [22s]
// Scene 9: Closing & Call to Action (3:12 - 3:26) [14s]
// Total Duration: ~3m 26s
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
        "Scene 1/9: Opening Hook · Purananuru RAG",
        '"This is Purananuru — a 2,000-year-old Tamil anthology of 400 poems on war, love, kings, and philosophy. I built an AI system to bring these ancient voices to life."'
      );
      if (abortTour) return;

      // =======================================================================
      // SCENE 2: Welcome Cards Tour (0:12 - 0:28) [16s]
      // =======================================================================
      setSceneInfo(
        "Scene 2/9: Homepage & Theme Cards Tour",
        '"The interface greets you in Tamil — வணக்கம். From here you can explore poem meanings, historical context, and literary themes in Tamil, English, or Thanglish."'
      );

      const cards = document.querySelectorAll("#cards .tile");
      for (let i = 0; i < cards.length && i < 4; i++) {
        if (abortTour) return;
        cards[i].style.transition = "transform 0.4s ease, outline 0.4s ease";
        cards[i].style.outline = "2px solid rgba(226, 135, 67, 0.9)";
        cards[i].style.transform = "translateY(-4px)";
        await waitWithCountdown(3, "Scene 2/9: Exploring Theme Cards", '"Explore poem meanings, historical context, ancient kings, and multilingual queries."');
        cards[i].style.outline = "none";
        cards[i].style.transform = "none";
      }
      await waitWithCountdown(2, "Scene 2/9: Ready for Search", '"All available from a single, intuitive search interface."');
      if (abortTour) return;

      // =======================================================================
      // SCENE 3: Query 1 · ஔவையார் அதியமான் பத்தி என்ன பாட்டு பாடினாங்க? (0:28 - 0:54)
      // =======================================================================
      setSceneInfo(
        "Scene 3/9: Query 1 · Poet & Patron Attribution (Avvaiyar & Adhiyamaan)",
        '"Let\'s test poet and patron attribution in Tamil: ஔவையார் அதியமான் பத்தி என்ன பாட்டு பாடினாங்க?"'
      );
      newChat();
      await sleep(1000);

      const q1 = "ஔவையார் அதியமான் பத்தி என்ன பாட்டு பாடினாங்க?";
      const typed1 = await typeQuery(q1, 45);
      if (!typed1 || abortTour) return;

      getComposerInput().value = "";
      grow();
      ask(q1);

      setSceneInfo(
        "Scene 3/9: Generating Response for Query 1...",
        '"Fuzzy and relational search identifies the special bond between Avvaiyar and King Adhiyamaan in Verse 101."'
      );
      await waitForResponse(35);
      if (abortTour) return;

      await smoothScrollDown(null, 1500);

      await waitWithCountdown(
        12,
        "Scene 3/9: Grounded Answer & Verse 101 Citation",
        '"Surfacing Verse 101: பலநாளும் தலைநாளும் — celebrating King Adhiyamaan\'s tireless generosity towards visiting bards."'
      );
      if (abortTour) return;

      // =======================================================================
      // SCENE 4: Query 2 · வரி வசூல் - யானை புகுந்த நிலம் போல பாழாக்கக் கூடாது (0:54 - 1:26)
      // =======================================================================
      setSceneInfo(
        "Scene 4/9: Query 2 · Conversational Tamil Parable (Tax Policy & Elephant)",
        '"Users can ask casual, real-world questions in spoken Tamil: வரி வசூல் பண்றப்போ முறையா மக்கள்கிட்ட இருந்து வாங்கணும், யானை புகுந்த நிலம் போல பாழாக்கக் கூடாதுனு அறிவுறுத்தும் பாட்டு எது?"'
      );
      newChat();
      await sleep(1200);

      const q2 = "வரி வசூல் பண்றப்போ முறையா மக்கள்கிட்ட இருந்து வாங்கணும், யானை புகுந்த நிலம் போல பாழாக்கக் கூடாதுனு அறிவுறுத்தும் பாட்டு எது?";
      const typed2 = await typeQuery(q2, 35);
      if (!typed2 || abortTour) return;

      getComposerInput().value = "";
      grow();
      ask(q2);

      setSceneInfo(
        "Scene 4/9: Retrieving Parable · Elephant in Paddy Field...",
        '"Hybrid search recognizes the metaphor and retrieves Verse 184: யானை புக்க புலம்."'
      );
      await waitForResponse(35);
      if (abortTour) return;

      await smoothScrollDown(null, 1600);

      await waitWithCountdown(
        14,
        "Scene 4/9: Verse 184 Retrieval & Statecraft Lessons",
        '"Verse 184 by Pisiranthaiyar — advising King Arivudai Nambi on balanced taxation without destroying the kingdom\'s wealth."'
      );
      if (abortTour) return;

      // =======================================================================
      // SCENE 5: Query 3 · What is the primary focus of 'Porulathikaram' in Tolkappiyam? (1:26 - 1:52)
      // =======================================================================
      setSceneInfo(
        "Scene 5/9: Query 3 · English Poetics Inquiry (Tolkappiyam Porulathikaram)",
        '"Now let\'s ask in English about Sangam poetics: What is the primary focus of the \'Porulathikaram\' chapter in Tolkappiyam?"'
      );
      newChat();
      await sleep(1200);

      const q3 = "What is the primary focus of the 'Porulathikaram' chapter in Tolkappiyam?";
      const typed3 = await typeQuery(q3, 38);
      if (!typed3 || abortTour) return;

      getComposerInput().value = "";
      grow();
      ask(q3);

      setSceneInfo(
        "Scene 5/9: Querying Poetics Theory & Porulathikaram...",
        '"Hybrid retrieval searches literary commentary and connects classical poetics to Puram verses."'
      );
      await waitForResponse(35);
      if (abortTour) return;

      await smoothScrollDown(null, 1500);

      await waitWithCountdown(
        12,
        "Scene 5/9: Grounded Poetics Analysis & Citations",
        '"The AI explains Porulathikaram poetics, akam/puram conventions, and ties the explanation directly to Sangam literature."'
      );
      if (abortTour) return;

      // =======================================================================
      // SCENE 6: Query 4 · தீதும் நன்றும் பிறர்தர வாரா தத்துவக் கருத்து (1:52 - 2:20)
      // =======================================================================
      setSceneInfo(
        "Scene 6/9: Query 4 · Classical Tamil Philosophical Analysis",
        '"Now let\'s ask a deep philosophical question in classical Tamil: தீதும் நன்றும் பிறர்தர வாரா - இப்பாடல் வரியின் தத்துவக் கருத்து யாது?"'
      );
      newChat();
      await sleep(1200);

      const q4 = "தீதும் நன்றும் பிறர்தர வாரா - இப்பாடல் வரியின் தத்துவக் கருத்து யாது?";
      const typed4 = await typeQuery(q4, 45);
      if (!typed4 || abortTour) return;

      getComposerInput().value = "";
      grow();
      ask(q4);

      setSceneInfo(
        "Scene 6/9: Generating Response in Classical Tamil...",
        '"The query processor detects Tamil script automatically and produces a rich literary commentary on Kaniyan Poongundranar\'s verse."'
      );
      await waitForResponse(35);
      if (abortTour) return;

      await smoothScrollDown(null, 1600);

      await waitWithCountdown(
        12,
        "Scene 6/9: Tamil Grounding & Poetic Insight",
        '"The AI responds in expressive, modern Tamil — highlighting that good and evil are internal, not caused by others (Verse 192)."'
      );
      if (abortTour) return;

      // =======================================================================
      // SCENE 7: Query 5 · Kaniyan Poongundranar paadina 'Yaadhum oore' எத்தனாவது பாட்டு? (2:20 - 2:48)
      // =======================================================================
      setSceneInfo(
        "Scene 7/9: Query 5 · Conversational Thanglish & Direct Verse Number Lookup",
        '"Here is mixed Thanglish querying a specific verse: Kaniyan Poongundranar paadina \'Yaadhum oore yaavarum kelir\' paadal புறநானூறு ல எத்தனாவது பாட்டு?"'
      );
      newChat();
      await sleep(1200);

      const q5 = "Kaniyan Poongundranar paadina 'Yaadhum oore yaavarum kelir' paadal புறநானூறு ல எத்தனாவது பாட்டு?";
      const typed5 = await typeQuery(q5, 38);
      if (!typed5 || abortTour) return;

      getComposerInput().value = "";
      grow();
      ask(q5);

      setSceneInfo(
        "Scene 7/9: AI Resolving Thanglish & Direct Verse Number...",
        '"The syllabic transliterator bridges Latin script to Tamil script, directly resolving Verse 192."'
      );
      await waitForResponse(30);
      if (abortTour) return;

      await smoothScrollDown(null, 1400);

      await waitWithCountdown(
        12,
        "Scene 7/9: Exact Verse Resolution (Verse 192)",
        '"The AI immediately confirms this is Verse 192 in Purananuru, providing bilingual context with full poet attribution."'
      );
      if (abortTour) return;

      // =======================================================================
      // SCENE 8: Literary Collections Tour (2:48 - 3:10) [22s total]
      // =======================================================================
      setSceneInfo(
        "Scene 8/9: Literary Collections · Themes, Poets, & Thinai",
        '"The Literary Collections section lets you browse by theme, by poet, or by tinai — the classical Sangam genre system."'
      );
      setView("collections");

      // Pause 7s while browsing themes
      await waitWithCountdown(
        7,
        "Scene 8/9: Browsing Themes & Poets",
        '"Browse War & Valor, Generosity, Kings & Cities, or famous poets like Avvaiyar, Kapilar, and Kaniyan Poongundranar."'
      );

      // Click "War & Valor"
      const warCard = document.querySelector("#panel .tile");
      if (warCard) {
        setSceneInfo(
          "Scene 8/9: Exploring 'War & Valor' Theme...",
          '"Each collection tile triggers an automatic retrieval query against the 400-poem corpus."'
        );
        warCard.style.outline = "2px solid #e28743";
        await sleep(1000);
        warCard.click();
        await waitForResponse(30);

        // 13 seconds pause for narration
        await waitWithCountdown(
          13,
          "Scene 8/9: War & Valor Collection Results",
          '"Each collection executes a real hybrid search query against the 400-verse database, surfacing thematic Sangam verses."'
        );
      }
      if (abortTour) return;

      // =======================================================================
      // SCENE 9: Closing & Call to Action (3:10 - 3:24) [14s]
      // =======================================================================
      await waitWithCountdown(
        14,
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
