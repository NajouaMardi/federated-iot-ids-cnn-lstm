import pandas as pd
#Reducing classes to main ones
PARENT_LABEL_MAP = {
    "BENIGN": "BENIGN",

    #DDOS
    "DDOS-ACK_FRAGMENTATION": "DDOS",
    "DDOS-HTTP_FLOOD": "DDOS",
    "DDOS-ICMP_FLOOD": "DDOS",
    "DDOS-ICMP_FRAGMENTATION": "DDOS",
    "DDOS-PSHACK_FLOOD": "DDOS",
    "DDOS-RSTFINFLOOD": "DDOS",
    "DDOS-SLOWLORIS": "DDOS",
    "DDOS-SYNONYMOUSIP_FLOOD": "DDOS",
    "DDOS-SYN_FLOOD": "DDOS",
    "DDOS-TCP_FLOOD": "DDOS",
    "DDOS-UDP_FLOOD": "DDOS",
    "DDOS-UDP_FRAGMENTATION": "DDOS",

    #DOS
    "DOS-HTTP_FLOOD": "DOS",
    "DOS-SYN_FLOOD": "DOS",
    "DOS-TCP_FLOOD": "DOS",
    "DOS-UDP_FLOOD": "DOS",

    #MIRAI
    "MIRAI-GREETH_FLOOD": "MIRAI",
    "MIRAI-GREIP_FLOOD": "MIRAI",
    "MIRAI-UDPPLAIN": "MIRAI",

    #RECON
    "RECON-HOSTDISCOVERY": "RECON",
    "RECON-OSSCAN": "RECON",
    "RECON-PINGSWEEP": "RECON",
    "RECON-PORTSCAN": "RECON",

    #Others
    "BACKDOOR_MALWARE": "BACKDOOR",
    "BROWSERHIJACKING": "BROWSERHIJACK",
    "COMMANDINJECTION": "COMMANDINJECTION",
    "DICTIONARYBRUTEFORCE": "BRUTEFORCE",
    "DNS_SPOOFING": "DNS_SPOOFING",
    "MITM-ARPSPOOFING": "MITM",
    "SQLINJECTION": "SQLINJECTION",
    "UPLOADING_ATTACK": "UPLOADING",
    "VULNERABILITYSCAN": "VULNERABILITYSCAN",
    "XSS": "XSS",
}

print("Loading CSV...")
df = pd.read_csv("CICIOT2023.csv")

print("Mapping labels...")
df["Label"] = df["Label"].map(PARENT_LABEL_MAP)

assert df["Label"].isna().sum() == 0, "Some labels were not mapped!"



out_path = "CICIOT2023_PARENT.csv"
df.to_csv(out_path, index=False)

print(f"Saved new dataset to {out_path}")
print("Final classes:", df["Label"].unique())
