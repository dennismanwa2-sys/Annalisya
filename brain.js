// === 3D Brain Visualization ===
let brainInitialized = false;
let brainScene, brainCamera, brainRenderer, brainGroup;

const raycaster = new THREE.Raycaster();
const mouse = new THREE.Vector2();

async function initBrain() {
  if (brainInitialized) return;
  brainInitialized = true;

  const container = document.getElementById("brain-container");

  brainScene = new THREE.Scene();
  brainCamera = new THREE.PerspectiveCamera(
    60,
    container.clientWidth / container.clientHeight,
    0.1,
    1000
  );
  brainCamera.position.z = 30;

  brainRenderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  brainRenderer.setSize(container.clientWidth, container.clientHeight);
  container.appendChild(brainRenderer.domElement);

  brainGroup = new THREE.Group();
  brainScene.add(brainGroup);

// Now playing
  try {
    const npRes = await fetch("/status/nowplaying?password=" + encodeURIComponent(appPassword));
    const np = await npRes.json();
    const npText = document.getElementById("np-text");
    const albumBg = document.getElementById("album-bg");

    const newText = (np.playing && np.song) ? np.song + " — " + np.artist : "Nothing playing";

    // Only update if it actually changed (avoids flicker)
    if (npText.textContent !== newText) {
      npText.style.opacity = "0";
      setTimeout(() => {
        npText.textContent = newText;
        npText.style.opacity = "1";
        if (np.playing && np.albumArt) {
          albumBg.style.backgroundImage = "url('" + np.albumArt + "')";
        } else {
          albumBg.style.backgroundImage = "none";
        }
      }, 250);
    }
  } catch (err) {
    console.error("Now playing load failed:", err);
  }


  addDragRotation(container);
  addNodeClicks(container);
  animateBrain();
  window.addEventListener("resize", onBrainResize);
}

function buildNodes(memories) {
  const nodeCount = memories.length;

  memories.forEach((memory, i) => {
    const phi = Math.acos(1 - 2 * (i + 0.5) / nodeCount);
    const theta = Math.PI * (1 + Math.sqrt(5)) * i;
    const radius = 12;

    const x = radius * Math.sin(phi) * Math.cos(theta);
    const y = radius * Math.sin(phi) * Math.sin(theta);
    const z = radius * Math.cos(phi);

    const geometry = new THREE.SphereGeometry(0.35, 16, 16);
    const material = new THREE.MeshBasicMaterial({ color: 0x4a9eff });
    const node = new THREE.Mesh(geometry, material);
    node.position.set(x, y, z);
    node.userData.memory = memory.content;
    brainGroup.add(node);

    const glowGeo = new THREE.SphereGeometry(0.6, 16, 16);
    const glowMat = new THREE.MeshBasicMaterial({
      color: 0x4a9eff,
      transparent: true,
      opacity: 0.15
    });
    const glow = new THREE.Mesh(glowGeo, glowMat);
    glow.position.set(x, y, z);
    brainGroup.add(glow);
  });
}

let autoRotate = true;
function animateBrain() {
  requestAnimationFrame(animateBrain);
  const brainView = document.getElementById("brain-view");
  if (!brainView || brainView.style.display === "none") return;

  if (autoRotate && brainGroup) {
    brainGroup.rotation.y += 0.002;
  }
  brainRenderer.render(brainScene, brainCamera);
}

function addDragRotation(container) {
  let isDragging = false;
  let moved = false;
  let prevX = 0, prevY = 0;

  container.addEventListener("mousedown", (e) => {
    isDragging = true;
    moved = false;
    autoRotate = false;
    prevX = e.clientX;
    prevY = e.clientY;
  });

  container.addEventListener("mouseup", () => {
    isDragging = false;
    autoRotate = true;
  });
  container.addEventListener("mouseleave", () => {
    isDragging = false;
    autoRotate = true;
  });

  container.addEventListener("mousemove", (e) => {
    if (!isDragging) return;
    const dx = e.clientX - prevX;
    const dy = e.clientY - prevY;
    if (Math.abs(dx) > 2 || Math.abs(dy) > 2) moved = true;
    brainGroup.rotation.y += dx * 0.005;
    brainGroup.rotation.x += dy * 0.005;
    prevX = e.clientX;
    prevY = e.clientY;
  });

  // expose whether the last interaction was a drag vs a click
  container._wasDrag = () => moved;
}

function addNodeClicks(container) {
  container.addEventListener("click", (e) => {
    // If the user was dragging, don't treat it as a node click
    if (container._wasDrag && container._wasDrag()) return;

    const rect = container.getBoundingClientRect();
    mouse.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    mouse.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;

    raycaster.setFromCamera(mouse, brainCamera);
    const intersects = raycaster.intersectObjects(brainGroup.children);

    const hit = intersects.find(obj => obj.object.userData.memory);
    if (hit) {
      showMemoryPopup(hit.object.userData.memory);
    } else {
      hideMemoryPopup();
    }
  });
}

function showMemoryPopup(text) {
  let popup = document.getElementById("memory-popup");
  if (!popup) {
    popup = document.createElement("div");
    popup.id = "memory-popup";
    document.getElementById("brain-view").appendChild(popup);
  }
  popup.textContent = text;
  popup.style.display = "block";
}

function hideMemoryPopup() {
  const popup = document.getElementById("memory-popup");
  if (popup) popup.style.display = "none";
}

function onBrainResize() {
  const container = document.getElementById("brain-container");
  if (!brainRenderer || !container.clientWidth) return;
  brainCamera.aspect = container.clientWidth / container.clientHeight;
  brainCamera.updateProjectionMatrix();
  brainRenderer.setSize(container.clientWidth, container.clientHeight);
}