from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from run_paths import run_root, REPO
ROOT = run_root()

# Columns removed during the initial cleaning pass. These are fields absent from
# the 148-column cleaned split files used in the experiment.
INITIAL_REMOVE = [
    'frame.encap_type','frame.number','frame.time','frame.time_epoch','frame.time_relative',
    'radiotap.channel.flags.cck','radiotap.channel.flags.ofdm','radiotap.channel.freq','radiotap.rxflags','radiotap.vendor_oui',
    'wlan.analysis.kck','wlan.analysis.kek','wlan.bssid','wlan.da','wlan.fcs.bad_checksum','wlan.fixed.beacon',
    'wlan.fixed.capabilities.ess','wlan.fixed.capabilities.ibss','wlan.ra','wlan.rsn.ie.gtk.key','wlan.rsn.ie.igtk.key',
    'wlan.rsn.ie.pmkid','wlan.sa','wlan.ssid','wlan.ta','wlan_radio.channel','wlan_radio.frequency',
    'wlan_rsna_eapol.keydes.msgnr','wlan_rsna_eapol.keydes.key_info.key_mic','eapol.keydes.key_len',
    'arp.hw.type','arp.proto.type','arp.hw.size','arp.proto.size','ip.dst','ip.src','data.data','icmpv6.ni.nonce',
    'tcp.ack_raw','tcp.analysis.reused_ports','tcp.checksum','tcp.payload','tcp.seq_raw','udp.payload','nbns','nbss.type','ldap',
    'smb.access.generic_execute','smb.access.generic_read','smb.access.generic_write','smb.flags.notify','smb.flags.response',
    'smb.flags2.nt_error','smb.flags2.sec_sig','smb.mid','smb.nt_status','smb.server_component','smb.pid.high','smb.tid',
    'smb2.acct','smb2.data_offset','smb2.domain','smb2.host','smb2.previous_sesid','smb2.session_flags','smb2.write_length',
    'dhcp.client_id.duid_ll_hw_type','dhcp.cookie','dhcp.hw.addr_padding','dhcp.ip.client','dhcp.ip.relay',
    'dhcp.option.broadcast_address','dhcp.option.dhcp_server_id','dhcp.option.router','dhcp.option.vendor.bsdp.message_type',
    'dns.ptr.domain_name','dns.resp.len','dns.retransmit_response','ssdp','http.next_request_in','http.next_response_in',
    'http.request.version','http.response.version','http.response_in','ssh.cookie','ssh.compression_algorithms_client_to_server_length',
    'ssh.compression_algorithms_server_to_client_length','ssh.direction','ssh.dh_gex.max','ssh.dh_gex.min','ssh.dh_gex.nbits',
    'ssh.encryption_algorithms_client_to_server_length','ssh.encryption_algorithms_server_to_client_length','ssh.host_key.length',
    'ssh.host_key.type_length','ssh.kex_algorithms_length','ssh.mac_algorithms_client_to_server_length',
    'ssh.mac_algorithms_server_to_client_length','ssh.message_code','ssh.mpint_length','ssh.packet_length',
    'ssh.packet_length_encrypted','ssh.padding_length','ssh.padding_string','ssh.protocol','ssh.server_host_key_algorithms_length',
    'tls.connection_id'
]

HIGH_CARDINALITY_REMOVE = [
    'http.file_data','nbss.continuation_data','dns.qry.name','dns.resp.name','http.request.line',
    'http.request.full_uri','http.response.line','http.response_for.uri','http.date','http.request.uri.query',
    'http.request.uri.query.parameter','http.request.uri.path','json.value.string','json.key','http.referer',
    'http.location','smb2.filename'
]

# These 40 fields remained categorical. All other object columns were explicitly
# coerced to numeric; six then became entirely empty on training and were removed.
CATEGORICAL = [
    'arp','arp.dst.hw_mac','arp.dst.proto_ipv4','arp.src.hw_mac','arp.src.proto_ipv4',
    'dhcp','dhcp.hw.mac_addr','dhcp.id','dhcp.ip.server','dns','dns.a','http.connection',
    'http.content_type','http.host','http.last_modified','http.request.method','http.response.code.desc',
    'http.response.phrase','http.server','llc','mdns','radiotap.present.tsft','smb2.protocol_id',
    'tls.app_data_proto','tls.handshake.version','wlan.country_info.code','wlan.fc.ds','wlan.tag','wlan.tag.length',
    'wlan_rsna_eapol.keydes.data','wlan_rsna_eapol.keydes.nonce','smb2.auth_frame','smb2.cmd','smb2.fid',
    'smb2.header_len','smb2.msg_id','dns.resp.ttl','dns.resp.len.1','dns.retransmit_request',
    'tls.handshake.extensions_key_share_group'
]

EXPECTED_EMPTY = ['smb2.buffer_code','smb2.pid','smb2.sesid','smb2.tid','dns.id','tls.record.version']


def clean_frame(df, numeric_like=None, empty_cols=None):
    X = df.drop(columns=['Label','SourceFile'] + INITIAL_REMOVE + HIGH_CARDINALITY_REMOVE, errors='ignore').copy()
    if numeric_like is None:
        object_cols = list(X.select_dtypes(include=['object', 'string']).columns)
        numeric_like = [c for c in object_cols if c not in CATEGORICAL]
    for c in numeric_like:
        if c in X:
            X[c] = pd.to_numeric(X[c], errors='coerce')
    if empty_cols is None:
        empty_cols = [c for c in X.columns if X[c].notna().sum() == 0]
    X = X.drop(columns=empty_cols, errors='ignore')
    return X, numeric_like, empty_cols

train = pd.read_csv(ROOT / 'AWID3_train.csv', low_memory=False)
validation = pd.read_csv(ROOT / 'AWID3_validation.csv', low_memory=False)
test = pd.read_csv(ROOT / 'AWID3_test.csv', low_memory=False)

X_train, numeric_like, empty_cols = clean_frame(train)
assert numeric_like and len(numeric_like) == 46
assert empty_cols == EXPECTED_EMPTY
X_val, _, _ = clean_frame(validation, numeric_like, empty_cols)
X_test, _, _ = clean_frame(test, numeric_like, empty_cols)

numeric = [c for c in X_train.columns if c not in CATEGORICAL]
assert len(numeric) == 83 and len(CATEGORICAL) == 40 and X_train.shape[1] == 123

preprocessor = ColumnTransformer([
    ('numeric', Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
    ]), numeric),
    ('categorical', Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', min_frequency=5)),
    ]), CATEGORICAL),
])

X_train_full = preprocessor.fit_transform(X_train)
X_val_full = preprocessor.transform(X_val)
X_test_full = preprocessor.transform(X_test)
feature_names = preprocessor.get_feature_names_out()
assert X_train_full.shape[1] == 252

joblib.dump(preprocessor, ROOT / 'AWID3_full_preprocessor_v3.joblib')
joblib.dump((X_train_full, train['Label'].to_numpy()), ROOT / 'train_full.joblib')
joblib.dump((X_val_full, validation['Label'].to_numpy()), ROOT / 'validation_full.joblib')
joblib.dump((X_test_full, test['Label'].to_numpy()), ROOT / 'test_full.joblib')
pd.DataFrame({'Feature': feature_names}).to_csv(ROOT / 'AWID3_full_feature_names_v3.csv', index=False)
print('train/validation/test:', X_train_full.shape, X_val_full.shape, X_test_full.shape)
