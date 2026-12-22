//! Narrow storage contract for a bounded catalog browser, independent of user data or the GPU.
use std::collections::HashSet;
use rusqlite::{params, Connection};
use spk_storage::catalog_db::*;
use tempfile::TempDir;

fn fixture(n: usize) -> (TempDir, CatalogDatabase) {
    let root = tempfile::tempdir().unwrap();
    let db = CatalogDatabase::create_or_open_catalog(&root.path().join("test.spkcatalog"), None).unwrap();
    let mut conn = Connection::open(db.db_path()).unwrap();
    let tx = conn.transaction().unwrap();
    for j in 0..n {
        let image = format!("img-{j:04}");
        let variant = format!("var-{j:04}");
        let name = if j < 4 {["ÖL.png", "ölfoto.png", "永远.png", "single.png"][j].to_string()} else { format!("group-{:02}.png",j%29) };
        let ts = if j%7 == 0 {None} else {Some("2025-02-04")};
        tx.execute("INSERT INTO images(id,path,norm_path,file_name,file_kind,file_size,capture_time_iso,imported_at_ms,added_at_ms,offline)
                    VALUES(?1,?1,?1,?2,'raster',?3,?4,?3,?3,1)", params![image,name,j%19,ts]).unwrap();
        tx.execute("INSERT INTO variants(id,image_id,position,rating,keywords_json) VALUES(?1,?2,1,?3,?4)",
                   params![variant,image,j%6,if j==0 {r#"["Straße"]"#} else {"[]"}]).unwrap();
        if j%10==0 {
            tx.execute("INSERT INTO variants(id,image_id,position,rating) VALUES(?1,?2,2,5)",params![format!("extra-{j:04}"),image]).unwrap();
        }
    }
    tx.commit().unwrap();
    (root,db)
}
fn walk(db:&CatalogDatabase,q:&ExtendedImageQuery,limit:usize) -> Vec<BrowserRow> {
    let mut rows=Vec::new();
    let mut next=None;
    loop {
        let p=db.browse_page(None,q,next.as_ref(),limit,false).unwrap();
        assert!(p.rows.len()<=limit && p.counts.is_none());
        assert!(next.is_none() || !p.rows.is_empty());
        rows.extend(p.rows); next=p.next;
        if next.is_none(){return rows;}
        assert!(rows.len()<5000,"paging did not advance");
    }
}
#[test]
fn browse_pages_635_originals_ties_in_both_directions_and_bounded_prefix() {
    let (_root,db)=fixture(635);
    let q=ExtendedImageQuery::default();
    let prefix=db.browse_page(None,&q,None,1,false).unwrap();
    let full=db.browse_page(None,&q,None,500,true).unwrap();
    assert!(prefix.counts.is_none());
    assert_eq!(full.counts,Some(BrowserCounts{rows:699,originals:635}));
    println!("default capture sort: 1-row prefix {} vs 500-row prefix {} SQLite VM steps (counts excluded)",prefix.fetch_vm_steps,full.fetch_vm_steps);
    assert!(prefix.fetch_vm_steps*8 < full.fetch_vm_steps,"first page should stop early, not enumerate the catalog");
    for descending in [false,true] {
        for sort_by in [ImageSortBy::CaptureDate,ImageSortBy::FileName,ImageSortBy::ImportDate,ImageSortBy::AddedDate,ImageSortBy::FileSize,ImageSortBy::Rating] {
            let q=ExtendedImageQuery{sort_by, descending,..Default::default()};
            let many=walk(&db,&q,47);
            let few=walk(&db,&q,509);
            assert_eq!(many.len(),699);
            assert_eq!(many.iter().map(|r|&r.key).collect::<HashSet<_>>().len(),699);
            assert!(many.iter().map(|r|&r.key).eq(few.iter().map(|r|&r.key)));
            assert!(many.iter().filter(|r|r.key.image_id=="img-0000").map(|r|r.record.variant_index).eq([1,2]));
        }
    }
}

#[test]
fn compatible_unicode_filters_counts_and_stable_key_when_legacy_id_changes() {
    let (_root,db)=fixture(45);
    let mut q=ExtendedImageQuery{sort_by:ImageSortBy::FileName, text:"ÖL".into(), ..Default::default()};
    let page=db.browse_page(None,&q,None,100,true).unwrap();
    assert_eq!(page.counts,Some(BrowserCounts{rows:3,originals:2}));
    let legacy=db.query_images_extended(None,&q,0,100).unwrap().0;
    assert!(page.rows.iter().map(|r|&r.record).eq(legacy.iter()));
    q.text="straẞe".into(); q.min_rating=5;
    let one=db.browse_page(None,&q,None,1,true).unwrap();
    assert_eq!(one.counts,Some(BrowserCounts{rows:1,originals:1}));
    assert_eq!(one.rows[0].key.variant_id,"extra-0000");
    q.text="single".into();q.min_rating=0;
    let orig=db.browse_page(None,&q,None,1,true).unwrap().rows.remove(0);
    assert_eq!(orig.record.id, "img-0003");
    let cloned=db.clone_variant("img-0003",None).unwrap();
    db.promote_variant("img-0003",&cloned.variant_id).unwrap();
    let after=db.browse_page(None,&q,None,4,true).unwrap();
    assert_eq!(after.counts,Some(BrowserCounts{rows:2,originals:1}));
    assert_eq!(after.rows[1].key,orig.key);
    assert_eq!(after.rows[1].record.id,"img-0003#var-0003");
    assert_eq!(after.rows[0].record.variant_index,1);
}

#[test]
fn scope_and_revision_are_checked_without_broadening_results() {
    let (root,db)=fixture(12);
    let q=ExtendedImageQuery::default();
    let next=db.browse_page(None,&q,None,1,true).unwrap().next.unwrap();
    let changed=ExtendedImageQuery{descending:true,..q.clone()};
    assert!(matches!(db.browse_page(None,&changed,Some(&next),1,false),Err(BrowserPageError::StaleCursor)));
    assert!(matches!(db.browse_page(Some(COL_TRASH),&q,Some(&next),1,false),Err(BrowserPageError::StaleCursor)));
    assert!(db.browse_page(Some(COL_RECENT_IMPORTS),&q,None,1,false).unwrap().rows.is_empty());
    assert!(matches!(db.browse_page(Some("missing-collection"),&q,None,1,false),Err(BrowserPageError::Catalog(_))));
    assert!(matches!(db.browse_page(None,&ExtendedImageQuery{keywords:vec!["x".into()],..q.clone()},None,1,false),Err(BrowserPageError::UnsupportedQuery)));
    assert!(db.browse_page(None,&q,None,513,false).is_err());
    db.set_trashed(&["img-0000".into()],true).unwrap();
    assert!(matches!(db.browse_page(None,&q,Some(&next),1,false),Err(BrowserPageError::StaleCursor)));
    let trash=db.browse_page(Some(COL_TRASH),&q,None,3,true).unwrap();
    assert_eq!(trash.counts,Some(BrowserCounts{rows:2,originals:1}));
    assert!(trash.rows.iter().all(|r|r.record.trashed && r.key.image_id=="img-0000"));
    let next=db.browse_page(None,&q,None,1,false).unwrap().next.unwrap();
    let writer=Connection::open(db.db_path()).unwrap();
    writer.execute("UPDATE images SET removed=1 WHERE id='img-0001'",[]).unwrap();
    assert!(matches!(db.browse_page(None,&q,Some(&next),1,false),Err(BrowserPageError::StaleCursor)));
    let remaining=db.browse_page(None,&q,None,20,true).unwrap();
    assert_eq!(remaining.counts,Some(BrowserCounts{rows:11,originals:10}));
    assert!(!remaining.rows.iter().any(|r|r.key.image_id=="img-0001"));
    let next=db.browse_page(None,&q,None,1,false).unwrap().next.unwrap();
    drop(db);
    let reopened=CatalogDatabase::create_or_open_catalog(&root.path().join("test.spkcatalog"),None).unwrap();
    assert!(matches!(reopened.browse_page(None,&q,Some(&next),1,false),Err(BrowserPageError::StaleCursor)));
}

#[test]
fn album_folder_and_batch_scopes_filter_before_sort_and_pagination() {
    let (_dir,db)=fixture(635);
    let mut conn=Connection::open(db.db_path()).unwrap();
    let t=conn.transaction().unwrap();
    for (cid,parent) in [("albumA", None),("albumB",None),("batch",Some(COL_RECENT_IMPORTS))] {
        t.execute("INSERT INTO collections(id,name,kind,parent_id) VALUES(?1,?1,'album',?2)",params![cid,parent]).unwrap();
    }
    let component = "\u{76f8}\u{518c}%_";
    for j in 0..635 {
        let img=format!("img-{j:04}");
        let dir=match j {0..=519=>format!(r"T:\{component}"),520..=574=>format!(r"T:\{component}\sub"),_=>format!(r"T:\{component}X")};
        let path=format!(r"{dir}\{img}.png");
        t.execute("UPDATE images SET path=?1,norm_path=?2 WHERE id=?3",params![path,path.to_lowercase(),img]).unwrap();
        if j<575 {t.execute("INSERT INTO collection_images(collection_id,image_id) VALUES('albumA',?1)",[&img]).unwrap();}
        if j>=572 {t.execute("INSERT INTO collection_images(collection_id,image_id) VALUES('albumB',?1)",[&img]).unwrap();}
        if j%3==0 {t.execute("INSERT INTO collection_images(collection_id,image_id) VALUES('batch',?1)",[&img]).unwrap();}
    }
    t.commit().unwrap();
    let folder=format!(r"folder:t:\{component}");
    for (scope,recursive,total) in [("albumA",true,575),("albumB",true,63),(&*folder,false,520),(&*folder,true,575),("volume:T:",false,635),(COL_RECENT_IMPORTS,true,212)] {
        let q=ExtendedImageQuery{sort_by:ImageSortBy::FileSize,descending:true,include_subfolders:recursive,..Default::default()};
        let first=db.browse_page(Some(scope),&q,None,500,true).unwrap();
        assert_eq!(first.counts.unwrap().originals,total,"{scope}");
        let next=first.next.clone();let mut actual=first.rows;
        if let Some(c)=next {
            assert!(matches!(db.browse_page(Some("albumB"),&q,Some(&c),500,true),Err(BrowserPageError::StaleCursor)));
            actual.extend(db.browse_page(Some(scope),&q,Some(&c),500,true).unwrap().rows);
        }
        let (expected,n)=db.query_images_extended(Some(scope),&q,0,1000).unwrap();
        assert_eq!(n,total);
        // Same scope, same matching variants; SQL additionally guarantees a deterministic ID tie-break.
        let keys=|items:Vec<String>|items.into_iter().collect::<std::collections::BTreeSet<_>>();
        assert_eq!(actual.len(),expected.len());
        assert_eq!(keys(actual.into_iter().map(|r|r.record.id).collect()),keys(expected.into_iter().map(|r|r.id).collect()));
    }
    let q=ExtendedImageQuery{text:"single".into(),..Default::default()};
    assert!(db.browse_page(Some("albumB"),&q,None,9,true).unwrap().rows.is_empty());
}

#[test]
fn facets_count_variants_in_the_whole_scope_and_leave_only_the_current_dimension_out() {
    let (_dir,db)=fixture(635);
    let conn=Connection::open(db.db_path()).unwrap();
    conn.execute_batch("INSERT INTO collections(id,name,kind) VALUES('review','Review','album');
        INSERT INTO collection_images(collection_id,image_id) SELECT 'review',id FROM images WHERE id<='img-0600';
        UPDATE images SET camera_model='TailCam',lens_model='TailLens' WHERE id='img-0599';
        UPDATE images SET camera_model='WrongScope' WHERE id>'img-0600';
        UPDATE variants SET film_stock='TailFilm' WHERE image_id='img-0599';").unwrap();
    let q=ExtendedImageQuery {min_rating:5,camera_models:vec!["TailCam".into()],..Default::default()};
    let f=db.browse_facet_counts(Some("review"),&q).unwrap();
    assert_eq!(f.total,1);assert_eq!(f.min_rating_counts,[1;6]);
    assert!(f.cameras.iter().any(|(v,n)|v=="Unknown" && *n>1));
    assert!(f.cameras.iter().any(|(v,n)|v=="TailCam" && *n==1));
    assert!(!f.cameras.iter().any(|(v,_)|v=="WrongScope"));
    assert_eq!(f.lenses,vec![("TailLens".into(),1)]);assert_eq!(f.films,vec![("TailFilm".into(),1)]);
    let q=ExtendedImageQuery{camera_models:vec!["NoCamera".into()],..Default::default()};
    let f=db.browse_facet_counts(Some("review"),&q).unwrap();
    assert_eq!(f.total,0);
    assert!(f.cameras.contains(&("NoCamera".into(),0)));
    assert_eq!(f.min_rating_counts,[0;6]);
}
