/* Frontend JavaScript for LSTM Text Generation Web App */

document.addEventListener('DOMContentLoaded', () => {
    const tempSlider = document.getElementById('temp-slider');
    const tempVal = document.getElementById('temp-val');
    const topkSlider = document.getElementById('topk-slider');
    const topkVal = document.getElementById('topk-val');
    const lengthSlider = document.getElementById('length-slider');
    const lengthVal = document.getElementById('length-val');

    tempSlider.addEventListener('input', (e) => tempVal.textContent = e.target.value);
    topkSlider.addEventListener('input', (e) => topkVal.textContent = e.target.value);
    lengthSlider.addEventListener('input', (e) => lengthVal.textContent = e.target.value);
});

function setSeed(text) {
    const seedInput = document.getElementById('seed-input');
    seedInput.value = text;
    seedInput.focus();
}

async function generateText() {
    const seedInput = document.getElementById('seed-input').value.trim();
    const temp = parseFloat(document.getElementById('temp-slider').value);
    const topK = parseInt(document.getElementById('topk-slider').value);
    const numWords = parseInt(document.getElementById('length-slider').value);

    const btn = document.getElementById('generate-btn');
    const spinner = document.getElementById('btn-spinner');
    const btnText = btn.querySelector('.btn-text');
    const outputBox = document.getElementById('output-box');
    const metricsBar = document.getElementById('metrics-bar');

    if (!seedInput) {
        alert("Please enter a seed prompt or select one of the chips!");
        return;
    }

    // UI Loading state
    btn.disabled = true;
    btnText.textContent = "Synthesizing...";
    spinner.style.display = "inline-block";
    outputBox.innerHTML = `<span style="color: #4facfe;">Generating sequence using Stacked LSTM...</span>`;

    try {
        const response = await fetch('/api/generate', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                seed: seedInput,
                temperature: temp,
                top_k: topK,
                num_words: numWords
            })
        });

        const data = await response.json();

        if (data.status === 'success') {
            // Typing effect
            animateTyping(outputBox, data.generated_text);

            // Metrics
            document.getElementById('metric-latency').textContent = data.latency_ms;
            document.getElementById('metric-words').textContent = data.num_words;
            document.getElementById('metric-temp').textContent = data.temperature;
            metricsBar.style.display = 'flex';
        } else {
            outputBox.innerHTML = `<span style="color: #ef4444;">Error: ${data.message}</span>`;
        }
    } catch (err) {
        outputBox.innerHTML = `<span style="color: #ef4444;">Network Error: Failed to reach web server.</span>`;
    } finally {
        btn.disabled = false;
        btnText.textContent = "Generate AI Text";
        spinner.style.display = "none";
    }
}

function animateTyping(element, text) {
    element.innerHTML = '';
    const words = text.split(' ');
    let i = 0;

    const interval = setInterval(() => {
        if (i < words.length) {
            element.innerHTML += (i === 0 ? '' : ' ') + words[i];
            i++;
        } else {
            clearInterval(interval);
        }
    }, 40);
}

function copyOutput() {
    const outputBox = document.getElementById('output-box');
    const textToCopy = outputBox.innerText;
    const copyStatus = document.getElementById('copy-status');

    if (!textToCopy || textToCopy.includes("Click \"Generate AI Text\"")) {
        return;
    }

    navigator.clipboard.writeText(textToCopy).then(() => {
        copyStatus.textContent = "Copied!";
        setTimeout(() => copyStatus.textContent = "Copy", 2000);
    }).catch(err => {
        console.error("Failed to copy text: ", err);
    });
}
