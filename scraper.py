import time
import json
import requests
from bs4 import BeautifulSoup

def scrapeCodeforcesSubmissions(contestId, count=100, outputFile="cf_dataset.json", validIndices=None):
    print(f"Fetching metadata for {count} submissions from contest {contestId}...")
    apiUrl = f"https://codeforces.com/api/contest.status?contestId={contestId}&from=1&count={count}"
    
    try:
        response = requests.get(apiUrl)
        response.raise_for_status()
        data = response.json()
    except Exception as e:
        print(f"Failed to fetch API: {e}")
        return

    if data["status"] != "OK":
        print("API Error:", data.get("comment", "Unknown error"))
        return

    submissions = data["result"]
    dataset = []
    
    # Standard User-Agent to avoid IP bans
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }

    for sub in submissions:
        # Filter for Accepted C++ submissions
        if sub.get("verdict") != "OK":
            continue
        lang = sub.get("programmingLanguage", "")
        if "C++" not in lang:
            continue
            
        subId = sub["id"]
        prob = sub["problem"]
        index = prob.get('index', '')
        
        # Filter by problem index if provided (e.g., C, D, E, F, G)
        if validIndices and (not index or index[0] not in validIndices):
            continue
            
        # Create a unique problem ID (e.g., "1900_A")
        probId = f"{prob.get('contestId')}_{index}"
        
        subUrl = f"https://codeforces.com/contest/{contestId}/submission/{subId}"
        print(f"Scraping submission {subId} (Problem {probId})...")
        
        try:
            pageResp = requests.get(subUrl, headers=headers)
            pageResp.raise_for_status()
            soup = BeautifulSoup(pageResp.text, "html.parser")
            
            # Extract raw code
            codeBlock = soup.find("pre", id="program-source-text")
            if codeBlock:
                codeText = codeBlock.text.strip()
                dataset.append({
                    "submission_id": subId,
                    "problem_id": probId,
                    "language": lang,
                    "code": codeText
                })
            else:
                print(f"  -> Could not find source code for {subId}")
                
        except Exception as e:
            print(f"  -> Failed to scrape {subUrl}: {e}")
            
        # CRITICAL: Sleep between requests
        time.sleep(1.5)

    with open(outputFile, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)
    
    print(f"\nSaved {len(dataset)} C++ submissions to {outputFile}")

if __name__ == "__main__":
    # Scrape 500 submissions from contest 2226, filtering for problems C, D, E, F, G
    validProblems = ["C", "D", "E", "F", "G"]
    scrapeCodeforcesSubmissions(contestId=2226, count=500, validIndices=validProblems)
