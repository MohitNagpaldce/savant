# Security and private inputs

Do not place confidential datasets, access tokens, cloud credentials, or private output tables in public issues or commits. Report code/security concerns privately to mht.nagpal@gmail.com. CSV inputs are parsed as text; Python data modules and pickle files are not executed. Run untrusted third-party inputs in a suitable isolated environment. Inspect Git history before publication; .gitignore cannot revoke prior disclosure.
