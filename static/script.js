function fetchDetection() {
    fetch("/get_detection")
        .then(res => res.json())
        .then(data => {
            const signBox = document.getElementById("sign");
            const statusBox = document.getElementById("status");

            signBox.innerText = data.sign;

            if (data.sign === "SAFE") {
                statusBox.innerText = "SAFE";
                statusBox.className = "safe";
            } else {
                statusBox.innerText = "WARNING";
                statusBox.className = "danger";
            }
        });
}

// 🔁 Update every 1 second
setInterval(fetchDetection, 1000);
