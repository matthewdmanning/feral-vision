export const meta = {
  name: 'check-dataset-in-bucket',
  description: 'Check that a dataset folder is stored in a Cloud Storage bucket',
}

// args: { bucket: "gs://<bucket>", folder: "<folder-name>" }
return agent(
  `Check operation, read-only. Is a folder named "${args.folder}" stored in ${args.bucket}?
Look under datasets/<source>/<split>/ first. Report the folder path inside the bucket and its object count, or "not found".`,
  { agentType: 'google-cloud-engineer' },
)
