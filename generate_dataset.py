# SPDX-License-Identifier: Apache-2.0
# Copyright 2025 Yash Dasari
"""Generate the synthetic, labelled log dataset in ``data/``.

Every label in ``error_types.txt`` gets three message templates. The first two
are used for the training set; the third is held out and used only for the
test set, so the test score measures how well a model copes with phrasings it
has never seen, not how well it memorised the training lines.

The output is deterministic for a given ``--seed``, and contains no real logs,
hosts, users or secrets.
"""

from __future__ import annotations

import argparse
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

from log_utils import load_error_types

DATA_DIR = Path("data")
SEED = 42
TRAIN_PER_LABEL = 40
TEST_PER_LABEL = 12

# label -> (components, [train template, train template, held-out test template])
TEMPLATES: dict[str, tuple[list[str], list[str]]] = {
    "ERROR_FileNotFoundException": (
        ["FileProcessor", "ConfigLoader", "ReportExporter"],
        [
            "Unable to open file {path}",
            "File {path} does not exist",
            "Could not locate {path}: no such file or directory",
        ],
    ),
    "ERROR_SQLTimeoutException": (
        ["DatabaseConnection", "DatabaseQuery", "OrderRepository"],
        [
            "Database connection timed out after {sec} seconds",
            "Query on table {table} exceeded timeout of {ms} ms",
            "Statement timed out waiting for the database after {sec}s",
        ],
    ),
    "ERROR_NullPointerException": (
        ["UserAuthenticator", "OrderService", "SessionManager"],
        [
            "User object is null",
            "Cannot invoke method {func}() on a null reference",
            "Attempted to read field '{field}' of a null object",
        ],
    ),
    "ERROR_ArithmeticException": (
        ["MathOperations", "BillingCalculator", "StatsAggregator"],
        [
            "Division by zero attempted",
            "Integer overflow while computing {func}",
            "/ by zero in {func} at line {line}",
        ],
    ),
    "ERROR_ParseException": (
        ["ConfigParser", "DateParser", "InputParser"],
        [
            "Unexpected token in input at line {line}, column {col}",
            "Unparseable date: '{baddate}'",
            "Failed to parse input near position {n}: unexpected character",
        ],
    ),
    "ERROR_AccessDeniedException": (
        ["SecurityManager", "FileSystem", "StorageService"],
        [
            "Insufficient permissions to read file {path}",
            "Permission denied writing to {path}",
            "Access to {path} denied for user {user}",
        ],
    ),
    "ERROR_ThreadLimitExceededException": (
        ["ThreadPool", "WorkerManager", "Scheduler"],
        [
            "Maximum thread limit ({n}) reached",
            "Cannot spawn worker thread: limit of {n} threads exceeded",
            "Thread count {n} hit the configured ceiling",
        ],
    ),
    "ERROR_SQLException": (
        ["DatabaseQuery", "ReportService", "DataAccess"],
        [
            "Syntax error in SQL statement: SELECT * FORM {table}",
            "Column '{field}' not found in table {table}",
            "SQL state 42000: malformed query against {table}",
        ],
    ),
    "ERROR_HttpClientErrorException": (
        ["APIHandler", "RestClient", "WebhookSender"],
        [
            "404 Not Found: {url}",
            "400 Bad Request from {url}",
            "Remote endpoint {url} returned HTTP {code4xx}",
        ],
    ),
    "ERROR_EventPublishException": (
        ["EventBus", "KafkaProducer", "NotificationPublisher"],
        [
            "Failed to publish event to topic {topic}",
            "Message broker rejected event {id} for topic {topic}",
            "Could not deliver event {id} to {topic}: broker unavailable",
        ],
    ),
    "ERROR_UndefinedReferenceException": (
        ["Compiler", "Linker"],
        [
            "Undefined reference to '{func}' in {cppfile}:{line}",
            "Undefined reference to '{libsym}'",
            "Linking failed: symbol '{func}' referenced but not defined",
        ],
    ),
    "ERROR_OutOfMemoryError": (
        ["ImageProcessor", "JVM", "BatchJob"],
        [
            "Java heap space",
            "GC overhead limit exceeded while processing batch {id}",
            "Unable to allocate {size} MB: heap exhausted",
        ],
    ),
    "ERROR_SocketTimeoutException": (
        ["NetworkProxy", "HttpClient", "PaymentGateway"],
        [
            "Read timed out after {ms} milliseconds",
            "Connect timed out to {host}:{port}",
            "No response from {host} within {ms} ms on socket read",
        ],
    ),
    "ERROR_IOException": (
        ["FileSystem", "DiskWriter", "LogRotator"],
        [
            "No space left on device",
            "Broken pipe while writing to {path}",
            "I/O error reading from {path}",
        ],
    ),
    "ERROR_TransactionRollbackException": (
        ["TransactionManager", "OrderService", "LedgerService"],
        [
            "Transaction rolled back due to constraint violation",
            "Transaction {id} aborted and rolled back",
            "Rolled back transaction {id} after commit failure",
        ],
    ),
    "ERROR_InvalidConfigurationException": (
        ["ConfigLoader", "AppBootstrap", "SettingsService"],
        [
            "Invalid database URL in configuration",
            "Configuration key '{key}' has invalid value '{val}'",
            "Setting {key}={val} is not allowed",
        ],
    ),
    "ERROR_ApiAuthenticationException": (
        ["APIClient", "PaymentGateway", "ExternalService"],
        [
            "Invalid API key provided",
            "API token rejected by {host}",
            "Authentication with remote API {host} failed: key {keyid} expired or revoked",
        ],
    ),
    "ERROR_RejectedExecutionException": (
        ["Executor", "TaskScheduler", "JobQueue"],
        [
            "Task rejected: executor queue is full ({n} tasks)",
            "Executor has been shut down; rejecting task {id}",
            "Cannot submit job {id}: work queue capacity {n} reached",
        ],
    ),
    "ERROR_FileCorruptionException": (
        ["FileProcessor", "BackupService", "ArchiveReader"],
        [
            "Checksum validation failed for file {path}",
            "Corrupted header detected in {path}",
            "File {path} is damaged: CRC mismatch",
        ],
    ),
    "ERROR_MigrationFailedException": (
        ["DatabaseMigration", "Flyway", "DeployManager"],
        [
            "Failed to apply database schema change",
            "Migration V{vint}__{migname} failed",
            "Upgrade script {vint} could not be applied; migration aborted",
        ],
    ),
    "ERROR_CertificateExpiredException": (
        ["SecurityManager", "TLSHandler", "HttpsClient"],
        [
            "SSL certificate has expired",
            "Certificate for {host} expired on {date}",
            "TLS handshake failed: server certificate is no longer valid (expired {date})",
        ],
    ),
    "ERROR_UnsupportedFormatException": (
        ["ImageProcessor", "MediaConverter", "DocumentImporter"],
        [
            "Unsupported image format: .{ext}",
            "Cannot read files of type .{ext}",
            "Format .{ext} is not supported by this importer",
        ],
    ),
    "ERROR_MessageDeserializationException": (
        ["MessageConsumer", "KafkaConsumer", "RpcServer"],
        [
            "Failed to deserialize message {id} from topic {topic}",
            "Invalid JSON payload in message {id}",
            "Could not decode payload of message {id}",
        ],
    ),
    "ERROR_ConnectionPoolExhaustedException": (
        ["DatabaseConnection", "HikariPool", "RedisClient"],
        [
            "No available connections in the pool",
            "Timed out waiting for a free connection (pool size {n})",
            "All {n} pooled connections are in use",
        ],
    ),
    "ERROR_DuplicateUserException": (
        ["UserManager", "SignupService", "AccountService"],
        [
            "Attempt to create user with existing email address",
            "User {email} already exists",
            "Signup rejected: account for {email} is already registered",
        ],
    ),
    "ERROR_NetworkInterfaceNotFoundException": (
        ["NetworkManager", "NetConfig", "VpnService"],
        [
            "Network interface {iface} not found",
            "No such device: {iface}",
            "Cannot bind to interface {iface}: interface does not exist",
        ],
    ),
    "ERROR_ConfigurationVersionMismatchException": (
        ["ConfigLoader", "ClusterManager", "ConfigSync"],
        [
            "Configuration version {ver} does not match expected {ver2}",
            "Config schema v{vint} is incompatible with this release",
            "Expected config format {ver2} but found {ver}",
        ],
    ),
    "ERROR_InvalidCredentialsException": (
        ["LoginService", "AuthService", "UserAuthenticator"],
        [
            "Invalid username or password for user {user}",
            "Login failed for {user}: bad credentials",
            "Credentials supplied by {user} were rejected",
        ],
    ),
    "ERROR_FileSizeLimitExceededException": (
        ["UploadService", "FileProcessor", "AttachmentHandler"],
        [
            "File {file} exceeds maximum upload size of {n} MB",
            "Upload rejected: {size} MB is larger than the {n} MB limit",
            "File {file} too large ({size} MB)",
        ],
    ),
    "ERROR_DeadlockException": (
        ["DatabaseQuery", "TransactionManager", "LockManager"],
        [
            "Deadlock detected while updating table {table}",
            "Transaction {id} chosen as deadlock victim",
            "Lock wait cycle detected between transactions {id} and {id2}",
        ],
    ),
    "ERROR_SMTPAuthenticationException": (
        ["EmailService", "MailSender", "NotificationService"],
        [
            "SMTP authentication failed for {email}",
            "535 Authentication credentials invalid on {host}",
            "Mail server {host} refused login for sender {email}",
        ],
    ),
    "ERROR_InvalidRequestException": (
        ["APIHandler", "RequestValidator", "Gateway"],
        [
            "Missing required parameter '{field}'",
            "Request body failed validation: field '{field}' is invalid",
            "Bad request to {endpoint}: '{field}' is malformed",
        ],
    ),
    "ERROR_ProfileUpdateException": (
        ["ProfileService", "UserManager", "AccountService"],
        [
            "Failed to update profile for user {user}",
            "Could not save profile changes for user id {id}",
            "Profile of {user} was not updated",
        ],
    ),
    "ERROR_CacheInitializationException": (
        ["CacheManager", "RedisClient", "AppBootstrap"],
        [
            "Failed to initialize cache {cache}",
            "Cache {cache} could not start: cannot connect to {host}",
            "Startup of cache layer {cache} failed",
        ],
    ),
    "ERROR_SchemaMigrationException": (
        ["SchemaManager", "DatabaseMigration", "Liquibase"],
        [
            "Schema migration to version {vint} failed on table {table}",
            "Cannot alter table {table}: column {field} already exists",
            "Schema change for {table} could not be applied",
        ],
    ),
    "ERROR_UnauthorizedAccessException": (
        ["SecurityFilter", "AdminController", "ApiGateway"],
        [
            "User {user} is not authorized to access {endpoint}",
            "Unauthorized request to {endpoint}: missing token",
            "Access to admin endpoint {endpoint} blocked for {user}",
        ],
    ),
    "ERROR_FileSystemQuotaExceededException": (
        ["StorageService", "FileSystem", "QuotaManager"],
        [
            "Disk quota exceeded for user {user}",
            "Quota of {n} GB reached on volume {volume}",
            "Storage limit for {user} on {volume} is used up",
        ],
    ),
    "ERROR_MissingConfigurationException": (
        ["ConfigLoader", "AppBootstrap", "EnvLoader"],
        [
            "Required configuration key '{key}' is missing",
            "Environment variable {envvar} is not set",
            "No value configured for {key}",
        ],
    ),
    "ERROR_SessionHijackingException": (
        ["SessionManager", "SecurityMonitor", "AuthService"],
        [
            "Session {id} used from a new IP address {ip}",
            "Possible session hijacking: token reused from {ip}",
            "Session {id} presented by unexpected client {ip}",
        ],
    ),
    "ERROR_DatabaseVersionMismatchException": (
        ["DatabaseConnection", "SchemaManager", "AppBootstrap"],
        [
            "Database version {ver} is not supported; requires {ver2}",
            "Server reports PostgreSQL {ver}, expected {ver2}",
            "Incompatible database engine version {ver}",
        ],
    ),
    "ERROR_BackupEncryptionException": (
        ["BackupService", "KeyManager", "ArchiveWriter"],
        [
            "Failed to encrypt backup {path}",
            "Encryption key {keyid} unavailable for backup job {id}",
            "Backup {path} could not be encrypted",
        ],
    ),
    "ERROR_AccountLockedException": (
        ["LoginService", "AuthService", "AccountService"],
        [
            "Account {user} is locked after {n} failed attempts",
            "Login blocked: account {user} locked",
            "User {user} cannot sign in until the account is unlocked",
        ],
    ),
    "ERROR_TemplateRenderingException": (
        ["TemplateEngine", "EmailService", "ReportRenderer"],
        [
            "Failed to render template {template}",
            "Variable '{field}' undefined in template {template}",
            "Rendering of {template} aborted",
        ],
    ),
    "ERROR_VirusScanException": (
        ["VirusScanner", "UploadService", "AttachmentHandler"],
        [
            "Malware detected in uploaded file {file}",
            "Antivirus scan failed for {file}",
            "File {file} flagged as infected",
        ],
    ),
    "ERROR_CacheEvictionException": (
        ["CacheManager", "RedisClient", "LocalCache"],
        [
            "Failed to evict entries from cache {cache}",
            "Eviction of key {key} from {cache} failed",
            "Cache {cache} could not remove stale entries",
        ],
    ),
    "ERROR_ConfigurationParseException": (
        ["ConfigLoader", "YamlParser", "SettingsService"],
        [
            "Could not parse configuration file {cfgfile}",
            "Invalid YAML in {cfgfile} at line {line}",
            "Malformed settings in {cfgfile}",
        ],
    ),
    "ERROR_UserProvisioningException": (
        ["ProvisioningService", "IdentitySync", "UserManager"],
        [
            "Failed to provision user {user} in directory",
            "SCIM sync could not create account {user}",
            "New user {user} was not provisioned",
        ],
    ),
    "ERROR_DataLossPotentialException": (
        ["ReplicationService", "StorageService", "WriteAheadLog"],
        [
            "Unflushed writes may be lost on shutdown ({n} records)",
            "Replica {node} lagging; potential data loss",
            "{n} records at risk of being lost",
        ],
    ),
    "ERROR_ApiVersionMismatchException": (
        ["APIClient", "RestClient", "Gateway"],
        [
            "API version {ver} not supported by server (expects {ver2})",
            "Client API v{vint} incompatible with {host}",
            "Server rejected request: unsupported api version {ver}",
        ],
    ),
    "ERROR_EventHandlerException": (
        ["EventBus", "EventDispatcher", "WebhookHandler"],
        [
            "Handler for event {event} threw an exception",
            "Event listener failed while processing {event}",
            "Error in handler processing event {event}",
        ],
    ),
    "WARNING_MemoryLowWarning": (
        ["MemoryManager", "SystemMonitor", "JVM"],
        [
            "Available memory below {pct}% threshold",
            "Free memory is low: {size} MB remaining",
            "Only {pct}% of memory still available",
        ],
    ),
    "WARNING_ConnectionResetWarning": (
        ["NetworkProxy", "HttpClient", "SocketServer"],
        [
            "Connection reset by peer {host}",
            "Peer {ip} closed the connection unexpectedly",
            "Socket to {host} was reset",
        ],
    ),
    "WARNING_ValidationWarning": (
        ["RequestValidator", "FormHandler", "DataImporter"],
        [
            "Field '{field}' has an unexpected value; using default",
            "Input record {id} failed soft validation",
            "Value for {field} looks invalid and was ignored",
        ],
    ),
    "WARNING_CacheEvictionWarning": (
        ["CacheManager", "LocalCache", "RedisClient"],
        [
            "Cache {cache} evicted {n} entries due to size limit",
            "High eviction rate on {cache}",
            "{n} items evicted from {cache}",
        ],
    ),
    "WARNING_DataInconsistencyWarning": (
        ["ReconciliationJob", "ReplicationService", "DataSync"],
        [
            "Record {id} differs between primary and replica",
            "Totals mismatch in table {table}",
            "Inconsistent data detected for record {id}",
        ],
    ),
    "WARNING_HighCPUUsageWarning": (
        ["SystemMonitor", "ResourceMonitor", "NodeAgent"],
        [
            "CPU usage at {pct}% for the last {n} minutes",
            "Process {proc} using {pct}% CPU",
            "Processor load high ({pct}%)",
        ],
    ),
    "WARNING_SessionExpirationWarning": (
        ["SessionManager", "AuthService", "WebServer"],
        [
            "Session {id} expires in {n} minutes",
            "Session for {user} about to expire",
            "Session {id} will time out soon",
        ],
    ),
    "WARNING_ServerDownWarning": (
        ["HealthChecker", "LoadBalancer", "ClusterManager"],
        [
            "Server {host} is not responding to health checks",
            "Backend {host} marked down",
            "Lost contact with server {host}",
        ],
    ),
    "WARNING_MemoryLeakWarning": (
        ["MemoryProfiler", "JVM", "SystemMonitor"],
        [
            "Heap usage grew {pct}% over {n} hours without release",
            "Possible memory leak in {proc}",
            "Retained memory keeps rising in {proc}",
        ],
    ),
    "WARNING_CacheMissWarning": (
        ["CacheManager", "LocalCache", "CDN"],
        [
            "Cache miss rate at {pct}% on {cache}",
            "Key {key} not found in cache {cache}",
            "Lookup of {key} missed {cache}",
        ],
    ),
    "WARNING_SlowQueryWarning": (
        ["DatabaseQuery", "QueryMonitor", "OrderRepository"],
        [
            "Query on {table} took {ms} ms",
            "Slow query detected: {sec}s on table {table}",
            "Statement against {table} ran longer than expected ({ms} ms)",
        ],
    ),
    "WARNING_HighMemoryUsageWarning": (
        ["SystemMonitor", "ResourceMonitor", "NodeAgent"],
        [
            "Memory usage at {pct}%",
            "Process {proc} using {size} MB of memory",
            "RAM utilisation is high ({pct}%)",
        ],
    ),
    "WARNING_RateLimitWarning": (
        ["ApiGateway", "RateLimiter", "APIClient"],
        [
            "Rate limit nearly reached for client {id}: {n} requests/min",
            "Throttling client {ip} after {n} requests",
            "Client {id} is close to its request quota",
        ],
    ),
    "WARNING_BackupIncompleteWarning": (
        ["BackupService", "ScheduledJob", "ArchiveWriter"],
        [
            "Backup job {id} finished with {n} skipped files",
            "Backup of {path} incomplete",
            "Nightly backup {id} did not cover all files",
        ],
    ),
    "WARNING_LowDiskSpaceWarning": (
        ["DiskMonitor", "SystemMonitor", "StorageService"],
        [
            "Disk {volume} has only {pct}% free",
            "Low disk space on {volume}: {size} MB left",
            "Volume {volume} almost full",
        ],
    ),
    "WARNING_CacheCoherenceWarning": (
        ["CacheManager", "DistributedCache", "ClusterManager"],
        [
            "Cache nodes disagree on value of key {key}",
            "Stale entry for {key} detected on node {node}",
            "Cache copies of {key} are out of sync",
        ],
    ),
    "WARNING_UnhealthyNodeWarning": (
        ["ClusterManager", "NodeAgent", "HealthChecker"],
        [
            "Node {node} reported unhealthy",
            "Node {node} failed {n} consecutive probes",
            "{node} is degraded",
        ],
    ),
    "WARNING_MemoryFragmentationWarning": (
        ["MemoryManager", "Allocator", "JVM"],
        [
            "Heap fragmentation at {pct}%",
            "Large free blocks unavailable due to fragmentation",
            "Memory is highly fragmented ({pct}%)",
        ],
    ),
    "WARNING_BackupStorageWarning": (
        ["BackupService", "StorageService", "ArchiveWriter"],
        [
            "Backup storage {volume} is {pct}% full",
            "Backup target {volume} running out of space",
            "Space for backups on {volume} is limited",
        ],
    ),
    "WARNING_PacketLossWarning": (
        ["NetworkMonitor", "NetworkManager", "VoipService"],
        [
            "Packet loss of {pct}% on interface {iface}",
            "Dropped {n} packets to {host}",
            "Packets to {host} are being lost",
        ],
    ),
    "WARNING_TrafficImbalanceWarning": (
        ["LoadBalancer", "TrafficManager", "Gateway"],
        [
            "Node {node} receiving {pct}% of traffic",
            "Uneven load distribution across backend pool",
            "Traffic skewed toward {node}",
        ],
    ),
    "WARNING_LargeObjectAllocationWarning": (
        ["JVM", "Allocator", "MemoryProfiler"],
        [
            "Allocated {size} MB object in {proc}",
            "Humongous allocation of {size} MB detected",
            "Very large object ({size} MB) created by {proc}",
        ],
    ),
    "WARNING_DeprecatedEndpointWarning": (
        ["APIHandler", "ApiGateway", "Router"],
        [
            "Endpoint {endpoint} is deprecated and will be removed in {ver}",
            "Client {id} called deprecated endpoint {endpoint}",
            "{endpoint} is scheduled for removal",
        ],
    ),
    "WARNING_BandwidthThrottling": (
        ["NetworkManager", "TrafficShaper", "CDN"],
        [
            "Bandwidth throttled to {n} Mbps on {iface}",
            "Upload rate limited for {host}",
            "Throughput capped at {n} Mbps",
        ],
    ),
}

_WORDS = ["order", "user", "invoice", "report", "session", "payment", "audit", "cart", "metrics", "export"]
_FUNCS = [
    "calculateTax",
    "validateUser",
    "encryptData",
    "parseJSON",
    "sendEmail",
    "createUser",
    "processPayment",
    "loadConfig",
    "refreshToken",
    "computeTotal",
    "resizeImage",
    "flushQueue",
]
_LIBSYMS = [
    "std::cout",
    "malloc",
    "pthread_create",
    "SQLite3_open",
    "glCreateShader",
    "cv::imread",
    "SSL_library_init",
    "mysql_real_connect",
    "zlibVersion",
    "curl_easy_init",
]
_EXTS = ["webp", "heic", "tiff", "avif", "psd", "xcf", "jxl", "raw"]
_TOPICS = ["orders.created", "users.updated", "payments.settled", "audit.events", "inventory.changed"]
_EVENTS = ["OrderCreated", "UserSignedUp", "PaymentFailed", "InvoiceSent", "CartAbandoned", "StockLow"]
_KEYS = ["db.url", "cache.ttl", "server.port", "auth.issuer", "queue.size", "smtp.host", "log.level"]
_ENVVARS = ["DATABASE_URL", "REDIS_URL", "SMTP_HOST", "API_BASE_URL", "QUEUE_NAME"]
_CACHES = ["sessionCache", "productCache", "userCache", "tokenCache", "pageCache"]
_TEMPLATES = ["welcome_email.html", "invoice.html", "reset_password.html", "weekly_report.md"]
_IFACES = ["eth0", "eth1", "ens3", "wlan0", "bond0", "tun0"]
_VOLUMES = ["/dev/sda1", "/dev/nvme0n1p2", "/mnt/data", "/var", "/backup"]
_PROCS = ["worker-3", "indexer", "report-builder", "api-server", "thumbnailer"]
_HOSTS = ["db", "api", "cache", "mail", "auth", "web"]
_MIGNAMES = ["add_orders_index", "create_audit_table", "drop_legacy_columns", "rename_user_email"]


def _fillers(rng: random.Random) -> dict:
    """Random values for template placeholders. All hosts and users are fictional."""

    def word():
        return rng.choice(_WORDS)

    def ver():
        return f"{rng.randint(1, 15)}.{rng.randint(0, 9)}.{rng.randint(0, 20)}"

    return {
        "path": f"/var/{rng.choice(['log', 'data', 'lib'])}/{word()}/{word()}_{rng.randint(1, 99)}"
        f".{rng.choice(['log', 'csv', 'json', 'bak', 'dat'])}",
        "file": f"{word()}_{rng.randint(1, 999)}.{rng.choice(['zip', 'pdf', 'png', 'exe', 'docx'])}",
        "cfgfile": f"config/{word()}.{rng.choice(['yaml', 'yml', 'toml', 'ini'])}",
        "cppfile": f"{word().capitalize()}Service.cpp",
        "sec": rng.choice([5, 10, 15, 30, 45, 60, 90, 120]),
        "ms": rng.choice([250, 800, 1500, 3000, 5000, 12000, 30000, 60000]),
        "n": rng.randint(2, 500),
        "pct": rng.randint(5, 99),
        "size": rng.choice([64, 128, 256, 512, 750, 1024, 2048, 4096]),
        "line": rng.randint(1, 400),
        "col": rng.randint(1, 80),
        "id": rng.randint(1000, 99999),
        "id2": rng.randint(1000, 99999),
        "vint": rng.randint(1, 60),
        "ver": ver(),
        "ver2": ver(),
        "table": rng.choice(["users", "orders", "invoices", "sessions", "products", "payments", "audit_log"]),
        "field": rng.choice(["email", "userId", "amount", "currency", "createdAt", "status", "address"]),
        "func": rng.choice(_FUNCS),
        "libsym": rng.choice(_LIBSYMS),
        "user": f"{rng.choice(['alice', 'bob', 'carol', 'dave', 'erin', 'frank'])}{rng.randint(1, 99)}",
        "email": f"{rng.choice(['alice', 'bob', 'carol', 'dave'])}{rng.randint(1, 99)}@example.com",
        "host": f"{rng.choice(_HOSTS)}-{rng.randint(1, 20)}.example.internal",
        "ip": f"10.{rng.randint(0, 255)}.{rng.randint(0, 255)}.{rng.randint(1, 254)}",
        "port": rng.choice([443, 5432, 6379, 8080, 9092, 3306]),
        "url": f"https://api.example.com/v{rng.randint(1, 3)}/{word()}s/{rng.randint(1, 9999)}",
        "endpoint": f"/api/v{rng.randint(1, 3)}/{word()}s",
        "code4xx": rng.choice([400, 404, 405, 409, 410, 422]),
        "topic": rng.choice(_TOPICS),
        "event": rng.choice(_EVENTS),
        "key": rng.choice(_KEYS),
        "keyid": f"kms-key-{rng.randint(100, 999)}",
        "val": rng.choice(["-1", "abc", "''", "9999999", "null"]),
        "envvar": rng.choice(_ENVVARS),
        "cache": rng.choice(_CACHES),
        "template": rng.choice(_TEMPLATES),
        "iface": rng.choice(_IFACES),
        "volume": rng.choice(_VOLUMES),
        "node": f"node-{rng.randint(1, 32)}",
        "proc": rng.choice(_PROCS),
        "ext": rng.choice(_EXTS),
        "migname": rng.choice(_MIGNAMES),
        "date": f"2025-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
        "baddate": f"{rng.randint(13, 40)}/{rng.randint(13, 40)}/20{rng.randint(10, 30)}",
    }


def make_line(label: str, template: str, components: list[str], rng: random.Random, when: datetime) -> str:
    severity, name = label.split("_", 1)
    message = template.format(**_fillers(rng))
    return f"{when:%Y-%m-%d %H:%M:%S} {severity} [{rng.choice(components)}] - {name}: {message}"


def generate(error_types, seed=SEED, train_per_label=TRAIN_PER_LABEL, test_per_label=TEST_PER_LABEL):
    """Return ``(train_lines, test_lines)``; test lines use only the held-out templates."""
    missing = [t for t in error_types if t not in TEMPLATES]
    if missing:
        raise ValueError(f"No templates for error types: {missing}")
    rng = random.Random(seed)  # nosec B311 - synthetic data, not security
    when = datetime(2025, 1, 25, 8, 0, 0)
    splits = {"train": [], "test": []}
    for label in error_types:
        components, templates = TEMPLATES[label]
        for split, count, choices in (
            ("train", train_per_label, templates[:2]),
            ("test", test_per_label, templates[2:]),
        ):
            seen: set[str] = set()
            attempts = 0
            while len(seen) < count and attempts < count * 50:
                attempts += 1
                line = make_line(label, rng.choice(choices), components, rng, when)
                message = line.split(" ", 2)[2]  # ignore the timestamp when de-duplicating
                if message not in seen:
                    seen.add(message)
                    when += timedelta(seconds=rng.randint(1, 30))
                    splits[split].append(line)
    for lines in splits.values():
        rng.shuffle(lines)
    return splits["train"], splits["test"]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Generate the synthetic train/test log dataset")
    parser.add_argument("--error-types", type=Path, default=Path("error_types.txt"))
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--train-per-label", type=int, default=TRAIN_PER_LABEL)
    parser.add_argument("--test-per-label", type=int, default=TEST_PER_LABEL)
    args = parser.parse_args(argv)

    try:
        train, test = generate(
            load_error_types(args.error_types), args.seed, args.train_per_label, args.test_per_label
        )
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, lines in (("train.txt", train), ("test.txt", test)):
        (args.out_dir / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(train)} training and {len(test)} test lines to {args.out_dir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
