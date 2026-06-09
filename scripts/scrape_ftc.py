import os
import time
import logging
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
import pandas as pd

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')

BASE_URL = "https://www.ftc.gov/enforcement/data"
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
FILES_DIR = os.path.join(OUT_DIR, 'ftc_files')


def ensure_dirs():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(FILES_DIR, exist_ok=True)


def fetch(url):
    headers = {
        'User-Agent': 'Mozilla/5.0 (compatible; DataCollector/1.0; +https://example.com)'
    }
    resp = requests.get(url, headers=headers, timeout=30)
    resp.raise_for_status()
    return resp


def save_table(table, idx):
    # Try to parse table into pandas DataFrame
    rows = []
    headers = []
    for tr in table.find_all('tr'):
        cells = tr.find_all(['th', 'td'])
        text_cells = [c.get_text(strip=True) for c in cells]
        if not text_cells:
            continue
        if tr.find('th') and not headers:
            headers = text_cells
        else:
            rows.append(text_cells)

    df = None
    try:
        if headers and all(len(r) == len(headers) for r in rows):
            df = pd.DataFrame(rows, columns=headers)
        else:
            df = pd.DataFrame(rows)
    except Exception:
        df = pd.DataFrame(rows)

    out_path = os.path.join(OUT_DIR, f'ftc_table_{idx+1}.csv')
    df.to_csv(out_path, index=False, encoding='utf-8-sig')
    logging.info('Saved table to %s', out_path)


def download_file(url, base=BASE_URL):
    full = urljoin(base, url)
    parsed = urlparse(full)
    fname = os.path.basename(parsed.path)
    if not fname:
        fname = parsed.netloc + '.bin'
    out_path = os.path.join(FILES_DIR, fname)
    if os.path.exists(out_path):
        logging.info('File exists, skipping: %s', out_path)
        return
    try:
        r = fetch(full)
        with open(out_path, 'wb') as f:
            f.write(r.content)
        logging.info('Downloaded file %s', out_path)
    except Exception as e:
        logging.warning('Failed to download %s: %s', full, e)


def main():
    ensure_dirs()
    logging.info('Fetching %s', BASE_URL)
    try:
        resp = fetch(BASE_URL)
    except Exception as e:
        logging.error('Failed to fetch page: %s', e)
        return

    soup = BeautifulSoup(resp.text, 'lxml')
    tables = soup.find_all('table')
    if tables:
        logging.info('Found %d tables', len(tables))
        for i, t in enumerate(tables):
            save_table(t, i)
    else:
        logging.info('No HTML <table> elements found; saving page HTML')
        html_path = os.path.join(OUT_DIR, 'ftc_page.html')
        with open(html_path, 'w', encoding='utf-8') as f:
            f.write(resp.text)
        logging.info('Saved page HTML to %s', html_path)

    # Find downloadable links (csv, xls, xlsx, pdf)
    for a in soup.find_all('a', href=True):
        href = a['href']
        if any(href.lower().endswith(ext) for ext in ('.csv', '.xls', '.xlsx', '.pdf')):
            download_file(href, BASE_URL)
            time.sleep(1)


if __name__ == '__main__':
    main()
