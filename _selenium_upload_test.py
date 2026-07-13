import os
import tempfile
import time

import pandas as pd
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.edge.options import Options
from selenium.webdriver.support import expected_conditions as ec
from selenium.webdriver.support.ui import WebDriverWait

# Build a distinctive test dataset so we can tell at a glance whether the app
# actually used it (different row count + a unique Car_Name value).
base = pd.read_csv("cardekho_data.csv")
test_df = base.head(50).copy()
test_df.loc[0, "Car_Name"] = "SELENIUM_TEST_CAR_UNIQUE"
test_path = os.path.join(tempfile.gettempdir(), "selenium_test_upload.xlsx")
test_df.to_excel(test_path, index=False)
print("Wrote test file:", test_path, "rows:", len(test_df))

options = Options()
options.add_argument("--headless=new")
options.add_argument("--no-sandbox")
options.add_argument("--disable-gpu")
# Fresh, isolated profile so there is zero chance of stale cache/cookies from
# any earlier browser tab affecting this run.
profile_dir = tempfile.mkdtemp(prefix="edge_profile_")
options.add_argument(f"--user-data-dir={profile_dir}")

driver = webdriver.Edge(options=options)
try:
    driver.get("http://localhost:8501")
    wait = WebDriverWait(driver, 30)

    # Wait for initial default-dataset training to finish.
    wait.until(ec.presence_of_element_located((By.XPATH, "//*[contains(text(), 'Model trained on')]")))
    initial_text = driver.find_element(By.XPATH, "//*[contains(text(), 'Model trained on')]").text
    print("INITIAL STATE:", initial_text)

    # Find the underlying <input type="file"> that Streamlit's uploader renders.
    file_input = wait.until(ec.presence_of_element_located((By.CSS_SELECTOR, "input[type='file']")))
    file_input.send_keys(test_path)

    # Give Streamlit time to upload the file and rerun the script.
    time.sleep(5)

    # Wait for the success message to update to reference the new filename.
    def success_mentions_test_file(d):
        elems = d.find_elements(By.XPATH, "//*[contains(text(), 'Model trained on')]")
        return elems[0].text if elems and "selenium_test_upload" in elems[0].text else False

    try:
        final_text = wait.until(success_mentions_test_file)
        print("FINAL STATE (uploaded file recognized):", final_text)
    except Exception:
        elems = driver.find_elements(By.XPATH, "//*[contains(text(), 'Model trained on')]")
        current = elems[0].text if elems else "<no success message found>"
        print("FINAL STATE (uploaded file NOT recognized within timeout):", current)
        print("PAGE SOURCE SNIPPET:")
        print(driver.page_source[:3000])
finally:
    driver.quit()
