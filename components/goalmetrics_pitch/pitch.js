(() => {
  const svg = document.getElementById("pitch");
  const playersLayer = document.getElementById("players");
  const counter = document.getElementById("counter");
  const status = document.getElementById("status");
  const removeButton = document.getElementById("remove");
  const toolbarButtons = Array.from(document.querySelectorAll("[data-mode]"));
  const roleNames = {
    shooter: "Shooter",
    defender: "Defender",
    teammate: "Teammate",
    goalkeeper: "Goalkeeper",
  };
  const limits = { shooter: 1, defender: 10, teammate: 10, goalkeeper: 1 };
  let state = { players: [], selectedId: null };
  let mode = "select";
  let draggingId = null;
  let pointerStart = null;
  let pointerMoved = false;
  let lastArgsState = "";
  let heightFrame = 0;

  function nextDisplayId(role, players = state.players) {
    const prefix = role === "defender" ? "D" : "T";
    const used = new Set(
      players
        .filter((player) => player.role === role)
        .map((player) => player.displayId),
    );
    for (let number = 1; number <= limits[role]; number += 1) {
      const displayId = `${prefix}${number}`;
      if (!used.has(displayId)) return displayId;
    }
    return null;
  }

  function cloneState(value) {
    const used = { defender: new Set(), teammate: new Set() };
    const players = [];
    for (const original of Array.isArray(value?.players) ? value.players : []) {
      const player = { ...original };
      if (player.role === "shooter" || player.role === "goalkeeper") {
        player.displayId = player.role === "shooter" ? "S" : "G";
      } else if (player.role === "defender" || player.role === "teammate") {
        const prefix = player.role === "defender" ? "D" : "T";
        const suffix = String(player.displayId || "").slice(prefix.length);
        const number = Number(suffix);
        const validId =
          String(number) === suffix &&
          number >= 1 &&
          number <= limits[player.role] &&
          !used[player.role].has(player.displayId);
        if (!validId) {
          let nextNumber = 1;
          while (used[player.role].has(`${prefix}${nextNumber}`)) nextNumber += 1;
          player.displayId = `${prefix}${nextNumber}`;
        }
        used[player.role].add(player.displayId);
      }
      players.push(player);
    }
    return {
      players,
      selectedId: value?.selectedId ?? null,
    };
  }

  function sendState() {
    window.parent.postMessage({
      isStreamlitMessage: true,
      type: "streamlit:setComponentValue",
      dataType: "json",
      value: cloneState(state),
    }, "*");
  }

  function setFrameHeight() {
    cancelAnimationFrame(heightFrame);
    heightFrame = requestAnimationFrame(() => {
      const shell = document.querySelector(".shell");
      const height = shell.getBoundingClientRect().height + 20;
      window.parent.postMessage({
        isStreamlitMessage: true,
        type: "streamlit:setFrameHeight",
        height: Math.ceil(height),
      }, "*");
    });
  }

  function coordinates(event) {
    const point = svg.createSVGPoint();
    point.x = event.clientX;
    point.y = event.clientY;
    const matrix = svg.getScreenCTM();
    if (!matrix) return { x: 0, y: 0 };
    const local = point.matrixTransform(matrix.inverse());
    return {
      x: Math.round(Math.max(0, Math.min(120, local.x)) * 100) / 100,
      y: Math.round(Math.max(0, Math.min(80, local.y)) * 100) / 100,
    };
  }

  function updateToolbar() {
    toolbarButtons.forEach((button) => {
      button.classList.toggle("active", button.dataset.mode === mode);
    });
    removeButton.disabled = !state.selectedId;
    const count = (role) => state.players.filter((player) => player.role === role).length;
    counter.textContent =
      `D ${count("defender")}/10 · A ${count("teammate")}/10 · GK ${count("goalkeeper")}/1`;
  }

  function updateMarkerScale() {
    const pixelsPerPitchUnit = svg.getBoundingClientRect().width / 120;
    if (!pixelsPerPitchUnit) return;
    const labelSize = Math.max(1.5, Math.min(4, 12 / pixelsPerPitchUnit));
    playersLayer.querySelectorAll("[data-player-id]").forEach((group) => {
      const player = state.players.find(
        (item) => item.id === group.getAttribute("data-player-id"),
      );
      if (!player) return;
      const labelLength = player.displayId.length;
      const radiusPixels = labelLength >= 3 ? 13 : labelLength === 2 ? 11 : 8.5;
      const radius = Math.max(1.45, Math.min(5.2, radiusPixels / pixelsPerPitchUnit));
      const circle = group.querySelector("circle");
      const label = group.querySelector(".number");
      if (circle) {
        circle.setAttribute("r", player.role === "shooter" ? radius * 1.12 : radius);
      }
      if (label) label.style.fontSize = `${labelSize}px`;
    });
  }

  function drawPlayers() {
    playersLayer.replaceChildren();
    state.players.forEach((player) => {
      const group = document.createElementNS("http://www.w3.org/2000/svg", "g");
      group.setAttribute("data-player-id", player.id);
      group.setAttribute("aria-label", `${roleNames[player.role]} ${player.displayId}`);
      const circle = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      circle.setAttribute("cx", player.x);
      circle.setAttribute("cy", player.y);
      circle.setAttribute("r", player.role === "shooter" ? "1.65" : "1.45");
      circle.setAttribute(
        "class",
        `marker marker-${player.role}${player.id === state.selectedId ? " selected" : ""}`,
      );
      const number = document.createElementNS("http://www.w3.org/2000/svg", "text");
      number.setAttribute("x", player.x);
      number.setAttribute("y", player.y);
      number.setAttribute("class", "number");
      number.textContent = player.displayId;
      group.append(circle, number);
      playersLayer.append(group);
    });
    updateMarkerScale();
    updateToolbar();
    setFrameHeight();
  }

  function setMode(nextMode) {
    mode = nextMode;
    status.textContent = "";
    updateToolbar();
  }

  function addPlayer(role, point) {
    if (role === "shooter") {
      const existing = state.players.find((player) => player.role === "shooter");
      if (existing) {
        existing.x = point.x;
        existing.y = point.y;
        state.selectedId = existing.id;
      } else {
        const player = {
          id: crypto.randomUUID(),
          role,
          displayId: role === "goalkeeper" ? "G" : "S",
          ...point,
        };
        state.players.push(player);
        state.selectedId = player.id;
      }
    } else {
      const count = state.players.filter((player) => player.role === role).length;
      if (count >= limits[role]) {
        status.textContent = `Maximum ${limits[role]} ${roleNames[role].toLowerCase()}${limits[role] === 1 ? "" : "s"}.`;
        return;
      }
      const player = {
        id: crypto.randomUUID(),
        role,
        displayId: role === "goalkeeper" ? "G" : nextDisplayId(role),
        ...point,
      };
      state.players.push(player);
      state.selectedId = player.id;
    }
    drawPlayers();
    sendState();
  }

  function removeSelected() {
    if (!state.selectedId) return;
    state.players = state.players.filter((player) => player.id !== state.selectedId);
    state.selectedId = null;
    drawPlayers();
    sendState();
  }

  toolbarButtons.forEach((button) => {
    button.addEventListener("click", () => setMode(button.dataset.mode));
  });
  removeButton.addEventListener("click", removeSelected);
  document.getElementById("reset").addEventListener("click", () => {
    state = { players: [], selectedId: null };
    setMode("select");
    status.textContent = "";
    drawPlayers();
    sendState();
  });

  svg.addEventListener("pointerdown", (event) => {
    event.preventDefault();
    svg.setPointerCapture(event.pointerId);
    const marker = event.target.closest("[data-player-id]");
    if (marker) {
      draggingId = marker.getAttribute("data-player-id");
      state.selectedId = draggingId;
      pointerStart = coordinates(event);
      pointerMoved = false;
      drawPlayers();
      return;
    }
    pointerStart = coordinates(event);
    pointerMoved = false;
  });

  svg.addEventListener("pointermove", (event) => {
    if (!pointerStart) return;
    const point = coordinates(event);
    if (draggingId) {
      const player = state.players.find((item) => item.id === draggingId);
      if (!player) return;
      if (Math.hypot(point.x - pointerStart.x, point.y - pointerStart.y) > 0.1) {
        pointerMoved = true;
      }
      player.x = point.x;
      player.y = point.y;
      drawPlayers();
    }
  });

  svg.addEventListener("pointerup", (event) => {
    if (!pointerStart) return;
    const point = coordinates(event);
    if (draggingId) {
      if (pointerMoved) drawPlayers();
      sendState();
    } else if (mode !== "select") {
      addPlayer(mode, point);
    } else if (!state.players.some((player) => player.role === "shooter")) {
      addPlayer("shooter", point);
    } else {
      state.selectedId = null;
      drawPlayers();
      sendState();
    }
    draggingId = null;
    pointerStart = null;
    pointerMoved = false;
  });

  svg.addEventListener("pointercancel", () => {
    draggingId = null;
    pointerStart = null;
    pointerMoved = false;
  });

  document.addEventListener("keydown", (event) => {
    if (event.key === "Delete" || event.key === "Backspace") {
      event.preventDefault();
      removeSelected();
    }
  });

  window.addEventListener("message", (event) => {
    const message = event.data;
    if (!message || message.isStreamlitMessage !== true) return;
    if (message.type === "streamlit:render") {
      const nextState = cloneState(message.args?.state);
      const serialized = JSON.stringify(nextState);
      if (serialized !== lastArgsState) {
        state = nextState;
        lastArgsState = serialized;
        drawPlayers();
      }
    }
  });

  const shell = document.querySelector(".shell");
  if ("ResizeObserver" in window) {
    new ResizeObserver(() => {
      updateMarkerScale();
      setFrameHeight();
    }).observe(shell);
  }
  window.addEventListener("resize", () => {
    updateMarkerScale();
    setFrameHeight();
  });

  window.parent.postMessage({
    isStreamlitMessage: true,
    type: "streamlit:componentReady",
    apiVersion: 1,
  }, "*");
  drawPlayers();
})();
