import subprocess
import time
import urllib.request
import sys

cmd = [
    sys.executable,
    '-m', 'streamlit', 'run', 'app.py',
    '--server.port', '8501',
    '--server.headless', 'true',
    '--browser.gatherUsageStats', 'false',
    '--server.address', '127.0.0.1'
]

print('Starting Streamlit server...')
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

try:
    # Wait for server startup
    started = False
    for attempt in range(25):
        time.sleep(1)
        try:
            with urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=2) as resp:
                if resp.status == 200:
                    health_txt = resp.read().decode('utf-8')
                    print(f'Server health check passed on attempt {attempt+1}: HTTP {resp.status} - {health_txt}')
                    started = True
                    break
        except Exception as e:
            if attempt % 5 == 0:
                print(f'Waiting for server startup... (attempt {attempt+1})')

    if not started:
        print('FAILED: Streamlit server did not respond within timeout.')
        proc.kill()
        stdout, stderr = proc.communicate(timeout=5)
        print('STDOUT:', stdout[:500])
        print('STDERR:', stderr[:500])
        sys.exit(1)

    with urllib.request.urlopen('http://localhost:8501', timeout=3) as resp:
        html = resp.read().decode('utf-8')
        print(f'Main page check: HTTP {resp.status}, response size: {len(html)} bytes')
        if 'Adsorption Dosage-Removal Predictor' in html or 'Streamlit' in html:
            print('Application HTML successfully loaded!')

finally:
    print('Terminating test server...')
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
    print('Server terminated cleanly.')
